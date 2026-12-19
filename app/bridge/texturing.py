"""Multi-atlas CUDA photo texturing for unified whole-video scenes.

Extends Codex's V3 photoobj logic cleanly inside app/bridge/ without modifying app/sequence/:
  - Supports multiple 4096x4096 photo atlases (default up to 3 atlases = 84 HD photos)
    so long 200s+ unified scenes achieve >95% direct HD photo projection instead of falling back
    to blurry vertex colors.
  - Adapts atlas tile grid automatically to portrait (7x4) vs landscape (4x7) videos.
  - Runs Codex's precompiled CUDA clean_geometry() and refine_colors() + validate.parse().
"""

import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from objwriter import Writer, bake_mesh
from patches import bridge
from reproject import clean_geometry, refine_colors
from scipy.sparse import csr_matrix
from sfm import read
from validate import parse

from bridge import photo_quality


def choose_tile_layout(width: int, height: int) -> tuple[int, int, int, int, int, int]:
    """Return (cols, rows, tilew, tileh, max_w, max_h) fitting inside 4096x4096 with 12px border."""
    if width > height:
        # Landscape: 4 columns x 7 rows = 28 slots, each up to 960x544
        return 4, 7, 1000, 584, 960, 544
    # Portrait / square: 7 columns x 4 rows = 28 slots, each up to 544x960
    return 7, 4, 584, 1000, 544, 960


def texture_multi_atlas(
    root: Path,
    cache: Path,
    out: Path,
    *,
    max_atlases: int = 6,
    slots_per_atlas: int = 28,
    refine_strength: float = 0.74,
    save_stats: bool = True,
    optimize: bool = False,
) -> dict:
    """Project original HD frames onto unified mesh across 1..max_atlases 4K PNG atlases."""
    poses = json.loads((cache / "poses.json").read_text(encoding="utf-8"))
    data = np.load(cache / "mesh.npz")
    V, F, N, C, B, good, cell = [
        data[k] for k in ("v", "f", "n", "c", "B", "good", "cell")
    ]
    dep = np.load(cache / "depth.npy", mmap_mode="r")
    h, w = dep.shape[1:]
    if optimize and any(any(p["D"]) for p in poses):
        raise ValueError("Optimized projection requires undistorted Bridge cameras")

    max_slots = max(1, int(max_atlases)) * int(slots_per_atlas)
    total_slots = min(max_slots, len(good))
    sel = good[np.rint(np.linspace(0, len(good) - 1, total_slots)).astype(int)]
    num_atlases = (total_slots + slots_per_atlas - 1) // slots_per_atlas

    extra, holes = bridge(V, F, N, C, cell)
    original = len(F)
    F = np.concatenate((F, extra), axis=0)
    clean = clean_geometry(V, F, poses, dep, good, cell, check_hidden=optimize)
    if not np.any(clean):
        raise ValueError("No supported surface after consistency check")

    edges = V[F]
    center = edges.mean(1)
    normal = np.cross(edges[:, 1] - edges[:, 0], edges[:, 2] - edges[:, 0])
    length = np.linalg.norm(normal, axis=1)

    local = ((V - np.median(V, axis=0)) @ B.T).astype("f")
    exported = np.round(local.astype("d"), 8)
    a, b, c_v = exported.astype("f")[F].transpose(1, 0, 2)
    out_area = np.linalg.norm(np.cross(b - a, c_v - a), axis=1)
    valid = clean & (length > 1.0e-10) & (out_area > 1.0e-10)
    if not np.any(valid):
        raise ValueError("Mesh collapsed at OBJ precision")

    F = F[valid]
    center = center[valid]
    normal = normal[valid] / length[valid, None]
    avg = C[F].mean(1) * 255.0
    fcount = len(F)

    first_im = read(root / "images" / poses[int(sel[0])]["name"])
    cols_g, rows_g, tilew, tileh, max_w, max_h = choose_tile_layout(
        first_im.shape[1], first_im.shape[0]
    )
    assert cols_g * rows_g >= slots_per_atlas

    scores = np.zeros((total_slots, fcount), "f")
    uv = None if optimize else np.empty((total_slots, len(V), 2), "f")
    cameras = []
    depth_conflicts = 0
    canvases = [np.zeros((4096, 4096, 3), "uint8") for _ in range(num_atlases)]

    for k, i in enumerate(sel):
        p = poses[int(i)]
        A = read(root / "images" / p["name"])
        ph, pw = A.shape[:2]
        if pw > max_w or ph > max_h:
            ss = min(max_w / pw, max_h / ph)
            A = cv.resize(A, None, fx=ss, fy=ss, interpolation=cv.INTER_AREA)
        H, W = A.shape[:2]
        atlas_idx = k // slots_per_atlas
        local_k = k % slots_per_atlas
        x0 = (local_k % cols_g) * tilew + 16
        y0 = (local_k // cols_g) * tileh + 16
        canvases[atlas_idx][y0 - 12 : y0 + H + 12, x0 - 12 : x0 + W + 12] = (
            cv.copyMakeBorder(A, 12, 12, 12, 12, cv.BORDER_REPLICATE)
        )

        T = np.array(p["T"], "f")
        K = np.array(p["K"], "f")
        resize = np.array([W / pw, H / ph], dtype="f")
        if optimize:
            ideal, img, z = photo_quality.project(V, T, K, resize)
            cameras.append((T, K, resize, np.array([x0 + 0.5, y0 + 0.5], "f")))
        else:
            D = p["D"][0]
            pc = V @ T[:3, :3].T + T[:3, 3]
            z = pc[:, 2]
            q = pc[:, :2] / np.maximum(z[:, None], 1e-5)
            ideal = q * K[0, 0] + K[:2, 2]
            proj = ideal + (ideal - K[:2, 2]) * (D * (q * q).sum(1, keepdims=True))
            img = (proj + 0.5) * resize - 0.5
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
        pixel = img[tri].mean(1)
        ix, iy = (pixel + 0.5).astype(int).T
        if optimize:
            vis, zmean, blocked = photo_quality.visible_samples(dep[int(i)], ideal[tri], z[tri])
            depth_conflicts += int(blocked.sum())
            # Eliminate collapsed projections before ranking so another view may win.
            a, b, c = img[tri].transpose(1, 0, 2)
            dx, dy = (b - a).T
            ex, ey = (c - a).T
            blocked |= np.abs(dx * ey - dy * ex) < 0.018
        else:
            zmean = z[tri].mean(1)
            nxy = ideal[tri].mean(1)
            xs, ys = ((nxy + 0.5) * 0.5).astype(int).T
            vis = dep[int(i), ys.clip(0, h - 1), xs.clip(0, w - 1)].astype("f")
            blocked = (vis > 0) & (vis < zmean * 0.925)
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
        value[(diff > 85) | blocked] = 0
        scores[k, ids] = value

    # Spatial label smoothing to keep contiguous surface patches on the same source photo.
    if optimize:
        best = photo_quality.photo_labels(scores, photo_quality.surface_neighbors(F, normal))
        del scores
        chosen = photo_quality.winner_uv(V, F, best, cameras)
        seltri = np.flatnonzero(best >= 0)
        coords = chosen[seltri]
    else:
        adj = csr_matrix(
            (np.ones(fcount * 3, "f"), (F.ravel(), np.repeat(np.arange(fcount), 3))),
            shape=(len(V), fcount),
        )
        neigh = adj.T @ adj
        neigh.setdiag(0)
        neigh.eliminate_zeros()
        den = np.maximum(1, np.asarray(neigh.sum(1)).ravel())
        prior = scores / (scores.max(0, keepdims=True) + 1.0e-8)
        smooth = prior.T
        for _ in range(4):
            smooth = prior.T * (0.16 + 0.84 * (neigh @ smooth) / den[:, None])
        best = smooth.argmax(1)
        best[scores.max(0) < 0.006] = -1
        seltri = np.flatnonzero(best >= 0)
        coords = uv[best[seltri, None], F[seltri]]
    delta1 = coords[:, 1] - coords[:, 0]
    delta2 = coords[:, 2] - coords[:, 0]
    area = np.abs(delta1[:, 0] * delta2[:, 1] - delta1[:, 1] * delta2[:, 0])
    best[seltri[area < 0.018]] = -1

    seltri = np.flatnonzero(best >= 0)
    back = np.flatnonzero(best < 0)
    if not len(seltri):
        raise ValueError("No valid camera projection")

    # Run CUDA multi-view color refinement per active atlas.
    C_refined = C.copy()
    refined_canvases = {}
    for atlas_idx in range(num_atlases):
        lo_k = atlas_idx * slots_per_atlas
        hi_k = lo_k + slots_per_atlas
        atlas_faces = np.flatnonzero((best >= lo_k) & (best < hi_k))
        if not len(atlas_faces):
            continue
        face_uv = np.full((len(F), 3, 2), -1, dtype="f")
        if optimize:
            face_uv[atlas_faces] = chosen[atlas_faces]
        else:
            face_uv[atlas_faces] = uv[best[atlas_faces, None], F[atlas_faces]]
        photo_img, C_out = refine_colors(
            root,
            V,
            F,
            face_uv,
            canvases[atlas_idx],
            C,
            poses,
            dep,
            good,
            cell,
            strength=refine_strength,
        )
        refined_canvases[atlas_idx] = (photo_img, atlas_faces)
        canvases[atlas_idx] = None
        if atlas_idx == 0:
            C_refined = C_out

    V_out = exported
    N_out = (N @ B.T).astype("f")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    orig = Path.cwd()
    try:
        os.chdir(out)
        wr = Writer()
        for atlas_idx, (photo_img, atlas_faces) in sorted(refined_canvases.items()):
            mat_name = "photos" if num_atlases == 1 else f"photos_{atlas_idx:02d}"
            wr.texture(mat_name, photo_img)
            packed = F[atlas_faces].astype("int64") + best[atlas_faces, None] * len(V)
            if optimize:
                unique, first, inv = np.unique(packed.ravel(), return_index=True, return_inverse=True)
                tex = chosen[atlas_faces].reshape(-1, 2)[first] / 4096.0
            else:
                unique, inv = np.unique(packed.ravel(), return_inverse=True)
                tex = uv[unique // len(V), unique % len(V)] / 4096.0
            ids = unique % len(V)
            wr.add("scene", mat_name, V_out[ids], inv.reshape(-1, 3), N_out[ids], tex)
        if len(back):
            bake_mesh(wr, V_out, F[back], N_out, np.clip(C_refined * 255, 0, 255))
        wr.close()
        stats = parse(Path("result"))
        assert stats["triangles"] == len(F)
        Path("result").rename("Model")
    finally:
        os.chdir(orig)

    meta = dict(
        selected_photos=int(total_slots),
        photo_atlases=len(refined_canvases),
        filtered_faces=int((~valid[:original]).sum()),
        conflict_faces=int((~clean[:original]).sum()),
        patched_faces=int(valid[original:].sum()),
        candidate_loops=holes,
        photos=int(len(seltri)),
        fallback=int(len(back)),
        photo_ratio=round(len(seltri) / max(1, len(F)), 4),
        vertices=stats["vertices"],
        faces=stats["triangles"],
        maps=len(stats["maps"]),
    )
    if optimize:
        meta["depth_conflict_projections"] = depth_conflicts
    if save_stats:
        (cache / "export.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
