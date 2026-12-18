"""Quantitative reprojection evaluator for exported OBJ + MTL + PNG models.

Renders the exported OBJ back into evenly spaced camera poses using CPU raycasting
and computes pixel hit rate (%) and RGB MAE (0..255) against the original frames.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(1, str(APP_DIR))

from base import o3  # noqa: E402


def load_obj_textured(model_dir: Path):
    """Parse Wavefront OBJ + MTL + PNGs into arrays for raycast evaluation."""
    obj_path = model_dir / "roof.obj"
    mtl_path = model_dir / "roof.mtl"
    tex = {}
    cur = None
    for line in mtl_path.read_text(encoding="ascii").splitlines():
        if line.startswith("newmtl "):
            cur = line.split()[1]
        elif line.startswith("map_Kd ") and cur is not None:
            fn = line.split(" ", 1)[1].strip()
            im = cv.imdecode(np.fromfile(model_dir / fn, dtype=np.uint8), cv.IMREAD_COLOR)
            if im is None:
                raise ValueError(f"Cannot read texture {fn}")
            tex[cur] = cv.cvtColor(im, cv.COLOR_BGR2RGB)

    lines = obj_path.read_text(encoding="ascii").splitlines()

    def parse_vec(pref, dim):
        data = [l[len(pref) :] for l in lines if l.startswith(pref)]
        return np.fromstring(" ".join(data), sep=" ", dtype=np.float32).reshape(len(data), dim)

    V = parse_vec("v ", 3)
    UV = parse_vec("vt ", 2)
    mat_names = list(tex.keys())
    mat_id = {m: i for i, m in enumerate(mat_names)}
    faces = []
    fmat = []
    cur_id = 0
    for line in lines:
        if line.startswith("usemtl "):
            cur_id = mat_id[line[7:].strip()]
        elif line.startswith("f "):
            parts = line[2:].split()
            tri = [int(p.split("/")[0]) - 1 for p in parts[:3]]
            faces.append(tri)
            fmat.append(cur_id)
    F = np.asarray(faces, dtype=np.int32)
    FM = np.asarray(fmat, dtype=np.int32)
    textures = [tex[m] for m in mat_names]
    return V, UV, F, FM, textures


def evaluate_job(
    job: Path,
    *,
    num_views: int = 30,
    scale: float = 0.5,
    preview_out: Path | None = None,
) -> dict:
    """Raycast the exported OBJ from num_views cameras and compare with original frames."""
    cache = job / "sweep" / "dense" / "00_0"
    model_dir = job / "baked" / "00_0" / "Model"
    poses = json.loads((cache / "poses.json").read_text(encoding="utf-8"))
    mesh_data = np.load(cache / "mesh.npz")
    B = mesh_data["B"].astype(np.float64)
    med_v = np.median(mesh_data["v"].astype(np.float64), axis=0)
    good = mesh_data["good"]

    V, UV, F, FM, textures = load_obj_textured(model_dir)
    o = o3()
    scene = o.t.geometry.RaycastingScene()
    scene.add_triangles(
        o.core.Tensor(V, dtype=o.core.Dtype.Float32),
        o.core.Tensor(F.astype(np.uint32), dtype=o.core.Dtype.UInt32),
    )

    sample_ids = good[np.rint(np.linspace(0, len(good) - 1, min(num_views, len(good)))).astype(int)]
    hit_rates = []
    maes = []
    preview_pairs = []

    for rank, idx in enumerate(sample_ids):
        p = poses[int(idx)]
        im_bgr = cv.imdecode(
            np.fromfile(job / "images" / p["name"], dtype=np.uint8),
            cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION,
        )
        H0, W0 = im_bgr.shape[:2]
        W, H = max(32, int(round(W0 * scale))), max(32, int(round(H0 * scale)))
        gt = cv.cvtColor(cv.resize(im_bgr, (W, H), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)

        K = np.array(p["K"], dtype=np.float64)
        K[:2] *= scale
        K[:2, 2] = (np.array(p["K"], dtype=np.float64)[:2, 2] + 0.5) * scale - 0.5
        T = np.array(p["T"], dtype=np.float64)
        R = T[:3, :3]
        t = T[:3, 3]

        # Transform camera into exported local frame: v_local = (v_world - med_v) @ B.T
        cam_origin_world = -R.T @ t
        cam_origin_local = (cam_origin_world - med_v) @ B.T

        yy, xx = np.indices((H, W), dtype=np.float64)
        dirs_cam = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx)], axis=-1)
        dirs_world = dirs_cam @ R
        dirs_local = dirs_world @ B.T
        dirs_local /= np.linalg.norm(dirs_local, axis=-1, keepdims=True)

        origins = np.broadcast_to(cam_origin_local, dirs_local.shape)
        rays = np.concatenate([origins, dirs_local], axis=-1).astype(np.float32)
        ans = scene.cast_rays(o.core.Tensor(rays))
        t_hit = ans["t_hit"].numpy()
        prim = ans["primitive_ids"].numpy()
        buv = ans["primitive_uvs"].numpy()

        hit = np.isfinite(t_hit) & (prim < len(F))
        hit_rates.append(float(hit.mean()))
        if not hit.any():
            continue

        rend = np.zeros_like(gt)
        h_idx = np.flatnonzero(hit.ravel())
        p_ids = prim.ravel()[h_idx]
        u_b = buv.reshape(-1, 2)[h_idx, 0]
        v_b = buv.reshape(-1, 2)[h_idx, 1]
        w_b = 1.0 - u_b - v_b
        tri_uv = UV[F[p_ids]]  # (M, 3, 2)
        interp_uv = (
            w_b[:, None] * tri_uv[:, 0]
            + u_b[:, None] * tri_uv[:, 1]
            + v_b[:, None] * tri_uv[:, 2]
        )
        mats = FM[p_ids]
        out_flat = rend.reshape(-1, 3)
        for m_i, tex_img in enumerate(textures):
            sel = mats == m_i
            if not np.any(sel):
                continue
            th, tw = tex_img.shape[:2]
            tx = np.clip(np.rint(interp_uv[sel, 0] * tw - 0.5).astype(int), 0, tw - 1)
            ty = np.clip(np.rint((1.0 - interp_uv[sel, 1]) * th - 0.5).astype(int), 0, th - 1)
            out_flat[h_idx[sel]] = tex_img[ty, tx]

        mae = float(np.abs(rend[hit].astype(np.float32) - gt[hit].astype(np.float32)).mean())
        maes.append(mae)
        if preview_out is not None and rank in (2, 10, 18, 26):
            pair = np.vstack([gt, rend])
            preview_pairs.append(pair)

    if preview_out is not None and preview_pairs:
        strip = np.hstack(preview_pairs)
        cv.imencode(".jpg", cv.cvtColor(strip, cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            str(preview_out)
        )

    return {
        "views_evaluated": len(sample_ids),
        "hit_rate_pct": round(float(np.mean(hit_rates)) * 100.0, 2),
        "rgb_mae": round(float(np.mean(maes)), 2) if maes else None,
        "rgb_mae_median": round(float(np.median(maes)), 2) if maes else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--views", type=int, default=30)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()
    res = evaluate_job(args.job.resolve(), num_views=args.views, scale=args.scale, preview_out=args.preview)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
