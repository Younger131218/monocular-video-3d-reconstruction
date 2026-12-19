"""Compare two Bridge exports on identical rays in the source NPZ camera frame."""

import argparse
import json
import re
from pathlib import Path

import cv2 as cv
import numpy as np

from compare import Model
from retouch import o3


def source_frame(job, frames, cameras):
    """Verify the input trajectory and the transform actually used by the OBJ writer."""
    cache = job / "sweep/dense/00_0"
    poses = json.loads((cache / "poses.json").read_text(encoding="utf-8"))
    if [p["original"] for p in poses] != frames:
        raise ValueError(f"Source frames do not match {job}")
    with np.load(cache / "mesh.npz") as mesh:
        rotation = mesh["B"].T
        median = np.median(mesh["v"], axis=0)
    scale, offset = 1.0, np.zeros(3)
    meta = cache / "scale.json"
    report = job / "bridge_report.json"
    if meta.is_file():
        info = json.loads(meta.read_text(encoding="utf-8"))
        scale = float(info["source_units_per_unit"])
        offset = np.array(info["source_origin"])
        expected = np.eye(4)
        expected[:3, :3] = scale * rotation
        expected[:3, 3] = offset + scale * median
        if not scale > 0 or not np.allclose(info["source_from_obj"], expected):
            raise ValueError(f"Invalid OBJ scale transform in {job}")
    elif report.is_file() and json.loads(report.read_text(encoding="utf-8")).get(
        "optimize"
    ):
        raise ValueError(f"Missing scale.json in {job}")
    cached = np.linalg.inv(np.array([p["T"] for p in poses]))
    expected = cameras.astype(float, copy=True)
    expected[:, :3, 3] = (expected[:, :3, 3] - offset) / scale
    if not np.allclose(cached, expected, atol=1e-6, rtol=1e-6):
        raise ValueError(f"Source camera trajectory does not match {job}")
    return scale, rotation, offset + scale * median


class Export:
    def __init__(self, job, frames, cameras):
        self.scale, self.rotation, self.origin = source_frame(job, frames, cameras)
        self.model = Model(job / "baked/00_0/Model")
        o = o3()
        self.scene = o.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o.core.Tensor(self.model.v.astype("f")),
            o.core.Tensor(self.model.faces.astype("uint32")),
        )

    def render(self, camera, directions):
        origin = (camera - self.origin) @ self.rotation / self.scale
        rays = np.concatenate(
            [np.broadcast_to(origin, directions.shape), directions @ self.rotation],
            axis=-1,
        )
        result = self.scene.cast_rays(o3().core.Tensor(rays.astype("f")))
        # Unnormalized rays have unit camera z. t_hit is axial depth in OBJ units.
        depth = result["t_hit"].numpy() * self.scale
        hit = np.isfinite(depth)
        face = result["primitive_ids"].numpy()[hit]
        u, v = result["primitive_uvs"].numpy()[hit].T
        weights = np.stack([1 - u - v, u, v], axis=1)
        uv = (self.model.uv[face] * weights[:, :, None]).sum(1)
        image = np.zeros((*depth.shape, 3), np.uint8)
        image[hit] = self.model.sample(face, uv)
        return depth, image


def compare(source, baseline, candidate, views=30, preview=None):
    """Report pooled pixel metrics. Depth is the model input, not a ground-truth scan."""
    if views < 1:
        raise ValueError("views must be positive")
    if preview and (
        preview.suffix.lower() != ".png"
        or preview.exists()
        or any(
            preview.resolve().is_relative_to(job.resolve())
            for job in (baseline, candidate)
        )
    ):
        raise ValueError("Use a new .png outside the input jobs for the preview")
    with np.load(source, allow_pickle=False) as data:
        frames = [
            re.sub(
                r"^b'(.*)'$",
                r"\1",
                x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x),
            )
            for x in data["frames"]
        ]
        cameras = data["camera_to_world"].astype(float)
        intrinsics = data["intrinsics"].astype(float)
        reference = data["depth"].astype("f")
        images = data["images"]
    jobs = [Export(p, frames, cameras) for p in (baseline, candidate)]
    n, h, w = reference.shape
    selected = np.rint(np.linspace(0, n - 1, min(views, n))).astype(int)
    y, x = np.indices((h, w))
    counts = np.zeros((2, 5), dtype=np.float64)
    valid_count = common_count = 0
    panels = []
    for rank, i in enumerate(selected):
        K = intrinsics[i]
        rays = (
            np.stack(
                [(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)],
                axis=-1,
            )
            @ cameras[i, :3, :3].T
        )
        rendered = [job.render(cameras[i, :3, 3], rays) for job in jobs]
        gt = images[i, ::-1].transpose(1, 2, 0) * 255
        z = reference[i]
        valid = (z > 0) & np.isfinite(z)
        common = valid & np.isfinite(rendered[0][0]) & np.isfinite(rendered[1][0])
        valid_count += int(valid.sum())
        common_count += int(common.sum())
        for j, (depth, rgb) in enumerate(rendered):
            hit = valid & np.isfinite(depth)
            error = (depth[hit] - z[hit]) / z[hit]
            counts[j] += [
                hit.sum(),
                (np.abs(error) <= 0.06).sum(),
                (error < -0.105).sum(),
                np.abs(gt[common] - rgb[common]).sum(dtype=float) / 3,
                np.abs(depth[common] / z[common] - 1).sum(dtype=float),
            ]
        if preview and rank in {0, len(selected) // 2, len(selected) - 1}:
            panels.append(
                np.hstack([gt.astype("uint8"), rendered[0][1], rendered[1][1]])
            )
    if not common_count:
        raise ValueError("No common hits on valid source depth")
    if panels:
        with preview.open("xb") as out:
            out.write(cv.imencode(".png", np.vstack(panels))[1].tobytes())
    result = {
        "views": len(selected),
        "valid_pixels": valid_count,
        "common_hits": common_count,
    }
    for label, job, row in zip(("baseline", "candidate"), jobs, counts):
        hit, agree, near, color, relative = row
        edge_mae, edges = job.model.edge_difference(with_count=True)
        result[label] = {
            "hit_pct": round(100 * hit / valid_count, 3),
            "consistent_pct": round(100 * agree / valid_count, 3),
            "too_near_pct": round(100 * near / valid_count, 3),
            "common_rgb_mae": round(color / common_count, 3),
            "common_depth_abs_rel_pct": round(100 * relative / common_count, 3),
            "photo_shared_edges": edges,
            "edge_rgb_mae": edge_mae,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--views", type=int, default=30)
    parser.add_argument("--preview", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
