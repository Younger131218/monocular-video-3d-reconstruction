"""Optional rigid grouping with a scale per independently solved monocular section.
Only emit an assembly when both shared tracks and shared camera poses pass checks.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pycolmap as pc

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))


def match(left, right):
    # Same image database makes the observation index stable across component solves.
    shared = sorted(set(left.images.keys()) & set(right.images.keys()))
    info = {"views": len(shared), "accepted": False}
    if len(shared) < 5:
        return None, info
    pairs = set()
    centers = []
    rotations = []
    for i in shared:
        a, b = left.images[i], right.images[i]
        assert a.name == b.name
        centers.append([a.projection_center(), b.projection_center()])
        rotations.append(
            a.cam_from_world().rotation.matrix().T
            @ b.cam_from_world().rotation.matrix()
        )
        both = set(a.get_observation_point2D_idxs()) & set(
            b.get_observation_point2D_idxs()
        )
        for j in both:
            pairs.add((a.points2D[int(j)].point3D_id, b.points2D[int(j)].point3D_id))
    info["pairs"] = len(pairs)
    if len(pairs) < 70:
        return None, info
    tracks = sorted(pairs)
    centers = np.array(centers)
    A, B = [
        np.array([r.points3D[t[k]].xyz for t in tracks])
        for k, r in enumerate([left, right])
    ]
    # Reserve 20% of point correspondences for a separate geometric check.
    check = np.arange(len(A)) % 5 == 0
    scene = np.median(
        np.linalg.norm(A[~check] - np.median(centers[:, 0], axis=0), axis=1)
    )
    if not np.isfinite(scene) or scene <= 1e-8:
        return None, info
    opt = pc.RANSACOptions()
    opt.max_error = 0.014 * scene
    opt.random_seed = 25
    opt.max_num_trials = 3000
    sim = pc.estimate_sim3d_robust(B[~check], A[~check], opt)
    if isinstance(sim, dict):
        sim = sim.get("tgt_from_src")
    if sim is None or not np.isfinite(sim.scale) or sim.scale <= 0:
        return None, info
    matrix = np.eye(4)
    matrix[:3] = sim.matrix()

    def residual(p, q):
        return (
            np.linalg.norm(p - (q @ matrix[:3, :3].T + matrix[:3, 3]), axis=1) / scene
        )

    # Stabilize scale when most tie points lie on one distant surface.
    # The fit uses only training points and consistent camera centers.
    for _ in range(3):
        mask = (~check) & (residual(A, B) < 0.014)
        cams = residual(centers[:, 0], centers[:, 1]) < 0.04
        if cams.sum() < 5 or mask.sum() < 35:
            break
        copies = max(1, int(mask.sum() / (2 * cams.sum())))
        a = np.vstack([A[mask], np.repeat(centers[cams, 0], copies, axis=0)])
        b = np.vstack([B[mask], np.repeat(centers[cams, 1], copies, axis=0)])
        update = pc.estimate_sim3d(b, a)
        if update is None or update.scale <= 0 or not np.isfinite(update.scale):
            break
        sim = update
        matrix[:3] = sim.matrix()
    err = residual(A[check], B[check])
    cam = residual(centers[:, 0], centers[:, 1])
    deg = np.rad2deg(
        np.arccos(
            (
                (
                    np.trace(
                        sim.rotation.matrix().T @ np.array(rotations), axis1=1, axis2=2
                    )
                    - 1
                )
                / 2
            ).clip(-1, 1)
        )
    )
    agree = (cam < 0.02) & (deg < 1.5)
    fraction = float(np.mean(err < 0.02))
    info.update(
        held_out=int(check.sum()),
        holdout_support=fraction,
        median_relative_error=float(np.median(err)),
        camera_support=float(np.mean(agree)),
        median_camera_error=float(np.median(cam)),
        median_angle_deg=float(np.median(deg)),
        scale=float(sim.scale),
    )
    if (
        fraction < 0.68
        or np.mean(agree) < 0.8
        or np.median(cam) > 0.012
        or np.median(deg) > 1.0
    ):
        return None, info
    info["accepted"] = True
    return matrix, info


def export_space(job, name):
    with np.load(job / "sweep/dense" / name / "mesh.npz") as m:
        t = np.eye(4)
        t[:3, :3] = m["B"]
        t[:3, 3] = -m["B"] @ np.median(m["v"], axis=0)
        return t


def estimate(job, keys):
    ledger = {}
    sets = []
    prev = None
    old = ""
    mat = np.eye(4)
    for name in keys:
        section, part = name.split("_")
        current = pc.Reconstruction(job / "blocks" / section / part)
        step = None
        if prev is not None:
            step, ledger[old + "->" + name] = match(prev, current)
        if step is None:
            sets.append({})
            mat = np.eye(4)
        else:
            mat = mat @ step
        sets[-1][name] = mat.copy()
        prev, old = current, name
    for group in sets:
        origin = export_space(job, next(iter(group)))
        for name in group:
            group[name] = (
                origin @ group[name] @ np.linalg.inv(export_space(job, name))
            ).tolist()
    return ledger, sets


def discard_overlap(points, faces, previous, step):
    """Remove a second surface only where four samples agree in space and orientation."""
    from base import o3

    o = o3()
    discard = np.zeros(len(faces), bool)
    centers = points[faces].mean(1)
    for scene, lo, hi, other_step in previous:
        tol = 1.05 * min(step, other_step)
        ids = np.flatnonzero(
            (~discard) & ((centers >= lo - tol) & (centers <= hi + tol)).all(1)
        )
        for start in range(0, len(ids), 16384):
            index = ids[start : start + 16384]
            xyz = points[faces[index]]
            normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
            samples = np.concatenate([centers[index, None], xyz], axis=1).astype("f")
            res = scene.compute_closest_points(o.core.Tensor(samples), nthreads=4)
            dist = np.linalg.norm(res["points"].numpy() - samples, axis=-1)
            cos = (res["primitive_normals"].numpy() * normal[:, None]).sum(2)
            near = (dist < tol).all(1) & (dist[:, 0] < 0.72 * tol)
            aligned = (cos[:, 0] > 0.68) & (cos.min(1) > 0.18)
            discard[index] = near & aligned
    return discard


def combine(job, dest, group):
    from base import o3

    o = o3()
    previous = []
    counts = {}
    dest.mkdir(parents=True, exist_ok=False)
    offset = 0
    with (
        (dest / "scene.obj").open("w", encoding="ascii", newline="\n") as out,
        (dest / "scene.mtl").open("w", encoding="ascii", newline="\n") as mtl,
    ):
        out.write(
            "# Registered sections, independent triangle sets\nmtllib scene.mtl\n"
        )
        for name, matrix in group.items():
            p = job / "baked" / name / "Model"
            for line in (p / "roof.mtl").read_text(encoding="ascii").splitlines():
                if line.startswith("newmtl "):
                    line = "newmtl " + name + "_" + line[7:]
                elif line.startswith("map_Kd "):
                    src = line[7:]
                    if Path(src).name != src or not src.endswith(".png"):
                        raise ValueError(src)
                    shutil.copyfile(p / src, dest / (name + "_" + src))
                    line = "map_Kd " + name + "_" + src
                mtl.write(line + "\n")
            lines = (p / "roof.obj").read_text(encoding="ascii").splitlines()

            def array(prefix, d):
                return np.fromstring(
                    " ".join(l[len(prefix) :] for l in lines if l.startswith(prefix)),
                    sep=" ",
                ).reshape(-1, d)

            M = np.array(matrix)
            R = M[:3, :3] / np.linalg.norm(M[0, :3])
            v = array("v ", 3) @ M[:3, :3].T + M[:3, 3]
            n = array("vn ", 3) @ R.T
            uv = array("vt ", 2)
            if not (len(v) == len(n) == len(uv)) or not np.isfinite(v).all():
                raise ValueError(name)

            groups = {}
            for l in lines:
                if l.startswith("usemtl "):
                    k = l[7:]
                    groups[k] = []
                if l.startswith("f "):
                    groups[k].append(l[2:])
            chunks = {}
            for key, faces in groups.items():
                tri = np.fromstring(
                    " ".join(faces).replace("/", " "), sep=" ", dtype=np.int64
                ).reshape(-1, 3, 3)
                if (
                    tri.min() < 1
                    or tri.max() > len(v)
                    or not np.all(tri == tri[:, :, :1])
                ):
                    raise ValueError("Misaligned OBJ image/position indices")
                chunks[key] = tri[:, :, 0] - 1
            all_faces = np.concatenate(list(chunks.values()))
            with np.load(job / "sweep/dense" / name / "mesh.npz") as cache:
                step = float(cache["cell"]) * float(np.linalg.norm(M[0, :3]))
            discard = discard_overlap(v, all_faces, previous, step)
            counts[name] = {
                "before": len(discard),
                "overlap": int(discard.sum()),
                "retained": int((~discard).sum()),
            }
            kept = all_faces[~discard]
            if len(kept) == 0:
                continue
            used, reverse = np.unique(kept.ravel(), return_inverse=True)
            xyz = v[used]
            compressed = reverse.reshape(-1, 3)
            scene = o.t.geometry.RaycastingScene(4)
            scene.add_triangles(
                o.core.Tensor(xyz.astype("f")),
                o.core.Tensor(compressed.astype("uint32")),
            )
            previous.append((scene, xyz.min(0), xyz.max(0), step))
            np.savetxt(out, xyz, fmt="v %.11f %.11f %.11f")
            np.savetxt(out, uv[used], fmt="vt %.9f %.9f")
            np.savetxt(out, n[used], fmt="vn %.8f %.8f %.8f")
            j = 0
            first = 0
            for key, tri in chunks.items():
                nfaces = int((~discard[j : j + len(tri)]).sum())
                j += len(tri)
                if nfaces:
                    out.write(f"g section_{name}_{key}\nusemtl {name}_{key}\ns off\n")
                    indices = compressed[first : first + nfaces] + offset + 1
                    np.savetxt(
                        out,
                        np.repeat(indices, 3, axis=1),
                        fmt="f %d/%d/%d %d/%d/%d %d/%d/%d",
                    )
                    first += nfaces
            offset += len(used)
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    start = time.perf_counter()
    job = args.job.resolve()
    keys = sorted(
        p.parent.parent.name for p in (job / "baked").glob("*/Model/roof.obj")
    )
    if not keys:
        raise ValueError("No validated components")
    ledger, sets = estimate(job, keys)
    print(json.dumps(ledger, indent=1), flush=True)
    if args.check_only:
        return
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    overlap = {}
    for i, group in enumerate(sets):
        if len(group) > 1:
            overlap[f"group_{i + 1:02d}"] = combine(
                job, dest / f"group_{i + 1:02d}", group
            )
    stats = {
        "overlap": overlap,
        "transforms": sets,
        "edges": ledger,
        "elapsed_s": round(time.perf_counter() - start, 3),
    }
    (dest / "registration.json").write_text(
        json.dumps(stats, indent=2), encoding="utf8"
    )
    print("elapsed", stats["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
