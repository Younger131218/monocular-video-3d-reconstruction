"""Choose a visible, sharp video frame for each face. Unsupported faces retain fused color."""

import json
import os
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from objwriter import Writer, bake_mesh
from patches import bridge
from reproject import clean_geometry, refine_colors
from scipy.sparse import csr_matrix
from sfm import read
from validate import parse


def texture(root, cache, out, *, save_stats=True):
    poses = json.loads((cache / "poses.json").read_text())
    data = np.load(cache / "mesh.npz")
    V, F, N, C, B, good, cell = [
        data[k] for k in ("v", "f", "n", "c", "B", "good", "cell")
    ]
    dep = np.load(cache / "depth.npy", mmap_mode="r")
    h, w = dep.shape[1:]
    # At most one 4K source atlas per part, with guard pixels around each photo.
    slots = min(28, len(good))
    sel = good[np.rint(np.linspace(0, len(good) - 1, slots)).astype(int)]
    extra, holes = bridge(V, F, N, C, cell)
    original = len(F)
    F = np.concatenate((F, extra), axis=0)
    clean = clean_geometry(V, F, poses, dep, good, cell)
    if not np.any(clean):
        raise ValueError("No supported surface after consistency check")
    edges = V[F]
    center = edges.mean(1)
    normal = np.cross(edges[:, 1] - edges[:, 0], edges[:, 2] - edges[:, 0])
    length = np.linalg.norm(normal, axis=1)
    # Simulate the actual 8-decimal OBJ coordinates read back as float32.
    # Near-coincident vertices can collapse after centering and rotation.
    local = ((V - np.median(V, axis=0)) @ B.T).astype("f")
    exported = np.round(local.astype("d"), 8)
    a, b, c = exported.astype("f")[F].transpose(1, 0, 2)
    out_area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    valid = clean & (length > 1.0e-10) & (out_area > 1.0e-10)
    if not np.any(valid):
        raise ValueError("Mesh collapsed at OBJ precision")
    F = F[valid]
    center = center[valid]
    normal = normal[valid] / length[valid, None]
    avg = C[F].mean(1) * 255
    fcount = len(F)
    scores = np.zeros((slots, fcount), "f")
    uv = np.empty((slots, len(V), 2), "f")
    tilew = 584
    tileh = 1000
    canvas = np.zeros((4096, 4096, 3), "uint8")
    for k, i in enumerate(sel):
        p = poses[i]
        A = read(root / "images" / p["name"])
        ph, pw = A.shape[:2]
        if A.shape[1] > 544 or A.shape[0] > 960:
            ss = min(544 / A.shape[1], 960 / A.shape[0])
            A = cv.resize(A, None, fx=ss, fy=ss, interpolation=cv.INTER_AREA)
        H, W = A.shape[:2]
        x0 = k % 7 * tilew + 16
        y0 = k // 7 * tileh + 16
        canvas[y0 - 12 : y0 + H + 12, x0 - 12 : x0 + W + 12] = cv.copyMakeBorder(
            A, 12, 12, 12, 12, cv.BORDER_REPLICATE
        )
        T = np.array(p["T"], "f")
        K = np.array(p["K"], "f")
        D = p["D"][0]
        pc = V @ T[:3, :3].T + T[:3, 3]
        z = pc[:, 2]
        q = pc[:, :2] / np.maximum(z[:, None], 1e-5)
        ideal = q * K[0, 0] + K[:2, 2]
        proj = ideal + (ideal - K[:2, 2]) * (D * (q * q).sum(1, keepdims=True))
        img = (proj + 0.5) * np.array([W / pw, H / ph], dtype="f") - 0.5
        uv[k] = img + [x0 + 0.5, y0 + 0.5]
        ok = (
            (img[:, 0] > 1)
            & (img[:, 1] > 1)
            & (img[:, 0] < W - 2)
            & (img[:, 1] < H - 2)
            & (z > 0)
        )
        ids = np.flatnonzero(ok[F].all(1))
        if len(ids) == 0:
            continue
        tri = F[ids]
        zmean = z[tri].mean(1)
        pixel = img[tri].mean(1)
        nxy = ideal[tri].mean(1)
        ix, iy = (pixel + 0.5).astype(int).T
        xs, ys = ((nxy + 0.5) * 0.5).astype(int).T
        vis = dep[i, ys.clip(0, h - 1), xs.clip(0, w - 1)].astype("f")
        dz = np.abs(vis - zmean) / np.maximum(zmean, 0.1 * cell)
        diff = np.abs(A[iy, ix, ::-1] - avg[ids]).mean(1)
        ray = center[ids] + T[:3, :3].T @ T[:3, 3]
        dist = np.linalg.norm(ray, axis=1)
        ang = -np.sum(normal[ids] * ray, 1) / np.maximum(dist, 1e-6)
        edge = np.minimum(np.minimum(ix, W - ix), np.minimum(iy, H - iy))
        high = np.where(vis <= 0, 0.25, 0.10 + 0.90 / (1 + (dz / 0.04) ** 2))
        value = (
            high
            * (0.15 + 0.85 * np.minimum(1, edge / 32.0))
            * np.maximum(0, ang) ** 0.72
            / ((0.44 + dist / (cell * 205)) * (1 + (diff / 44) ** 2))
        )
        value[(diff > 85) | ((vis > 0) & (vis < zmean * 0.925))] = 0
        scores[k, ids] = value
    # Smooth labels only among genuinely visible candidates.
    A = csr_matrix(
        (np.ones(fcount * 3, "f"), (F.ravel(), np.repeat(np.arange(fcount), 3))),
        shape=(len(V), fcount),
    )
    neigh = A.T @ A
    neigh.setdiag(0)
    neigh.eliminate_zeros()
    den = np.maximum(1, np.asarray(neigh.sum(1)).ravel())
    prior = scores / (scores.max(0, keepdims=True) + 1.0e-8)
    smooth = prior.T
    for _ in range(3):
        smooth = prior.T * (0.18 + 0.82 * (neigh @ smooth) / den[:, None])
    best = smooth.argmax(1)
    best[scores.max(0) < 0.006] = -1
    seltri = np.flatnonzero(best >= 0)
    picks = best[seltri]
    src = F[seltri]
    coords = uv[picks[:, None], src]
    delta1 = coords[:, 1] - coords[:, 0]
    delta2 = coords[:, 2] - coords[:, 0]
    area = np.abs(delta1[:, 0] * delta2[:, 1] - delta1[:, 1] * delta2[:, 0])
    best[seltri[area < 0.018]] = -1
    seltri = np.flatnonzero(best >= 0)
    back = np.flatnonzero(best < 0)
    if not len(seltri):
        raise ValueError("No valid camera projection")
    face_uv = np.full((len(F), 3, 2), -1, dtype="f")
    face_uv[seltri] = uv[best[seltri, None], F[seltri]]
    canvas, C = refine_colors(root, V, F, face_uv, canvas, C, poses, dep, good, cell)
    packed = F[seltri].astype("int64") + best[seltri, None] * len(V)
    unique, inv = np.unique(packed.ravel(), return_inverse=True)
    ids = unique % len(V)
    tex = uv[unique // len(V), ids] / 4096.0
    # Work in a Z-up local frame with uniform positive scale, retain separate components.
    V = exported
    N = (N @ B.T).astype("f")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    orig = Path.cwd()
    try:
        os.chdir(out)
        wr = Writer()
        wr.texture("photos", canvas)
        wr.add("scene", "photos", V[ids], inv.reshape(-1, 3), N[ids], tex)
        if len(back):
            bake_mesh(wr, V, F[back], N, np.clip(C * 255, 0, 255))
        wr.close()
        stats = parse(Path("result"))
        assert stats["triangles"] == len(F)
        Path("result").rename("Model")
    finally:
        os.chdir(orig)
    meta = dict(
        filtered_faces=int((~valid[:original]).sum()),
        conflict_faces=int((~clean[:original]).sum()),
        patched_faces=int(valid[original:].sum()),
        candidate_loops=holes,
        photos=len(seltri),
        fallback=len(back),
        vertices=stats["vertices"],
        faces=stats["triangles"],
        maps=len(stats["maps"]),
    )
    if save_stats:
        (cache / "export.json").write_text(json.dumps(meta))
    return meta


def run(root, dest, which=None):
    t = time.perf_counter()
    for fn in sorted((root / "sweep/dense").glob("*/mesh.npz")):
        key = fn.parent.name
        if which and key not in which:
            continue
        try:
            print(
                key,
                texture(root, fn.parent, dest / key),
                round(time.perf_counter() - t, 3),
                flush=True,
            )
        except (ValueError, AssertionError, RuntimeError) as err:
            print("export failed", key, repr(err), flush=True)
            (fn.parent / "export_error.txt").write_text(repr(err), encoding="utf-8")
