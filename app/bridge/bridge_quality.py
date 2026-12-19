"""Optional Bridge geometry filters in a shared, dimensionless camera frame."""

import cv2 as cv
import numpy as np


def check_cameras(intrinsics, c2w):
    """TSDF and photo projection both require a rigid pinhole camera."""
    rotation = c2w[:, :3, :3]
    if not np.allclose(
        rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-3
    ) or np.any(np.linalg.det(rotation) <= 0):
        raise ValueError("Optimized fusion requires rigid camera_to_world rotations")
    if not np.allclose(intrinsics[:, 2], [0, 0, 1], atol=1e-6) or not np.allclose(
        intrinsics[:, [0, 1], [1, 0]], 0, atol=1e-6
    ):
        raise ValueError("Optimized fusion requires pinhole intrinsics without skew")


def normalize_scene(depth, c2w):
    """Normalize owned input arrays in place, preserving camera baselines and rotations."""
    medians = []
    for z in depth:
        valid = z[np.isfinite(z) & (z > 0)]
        if not len(valid):
            raise ValueError("Each frame needs positive finite depth")
        medians.append(np.median(valid))
    scale = float(np.median(medians))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot determine a common scene scale")
    origin = c2w[0, :3, 3].copy()
    c2w[:, :3, 3] -= origin
    c2w[:, :3, 3] /= scale
    depth /= scale
    return scale, origin


def source_from_obj(scale, origin, vertices, basis):
    """Map homogeneous column vectors from the exported OBJ to source NPZ units."""
    transform = np.eye(4)
    transform[:3, :3] = scale * basis.T
    transform[:3, 3] = origin + scale * np.median(vertices, axis=0)
    return transform


def supported_depth(depth, threshold):
    """Reject isolated depths and trim one pixel only on broad foreground surfaces."""
    z = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype("f")
    factor = np.float32(np.exp(threshold))
    padded = cv.copyMakeBorder(z, 1, 1, 1, 1, cv.BORDER_CONSTANT)
    support = np.zeros_like(z, dtype=np.uint8)
    h, w = z.shape
    for y in range(3):
        for x in range(3):
            if y == x == 1:
                continue
            neighbor = padded[y : y + h, x : x + w]
            support += (neighbor <= z * factor) & (z <= neighbor * factor)
    z[support < 2] = 0
    # Does a 7x7 foreground patch contain this pixel? Preserve thinner strips.
    # A missing value cannot create an edge or count toward a complete patch.
    jump = cv.dilate(z, None) > z * factor
    if jump.any():
        kernel = np.ones((7, 7), np.uint8)
        max_z = cv.dilate(
            np.where(z > 0, z, np.inf),
            kernel,
            borderType=cv.BORDER_CONSTANT,
            borderValue=float("inf"),
        )
        broad = cv.erode(max_z, kernel) <= z * factor
        z[jump & broad] = 0
    return z


def smooth_depth(z):
    """Denoise within one surface without filling invalid pixels or erasing narrow strips."""
    mid = cv.medianBlur(z, 3)
    filtered = np.where(np.abs(mid - z) <= 0.04 * z, mid, z)
    # A bilateral kernel on log depth uses the same relative bandwidth at all distances.
    valid = filtered > 0
    log_z = np.log(np.where(valid, filtered, 1.0))
    log_z[~valid] = -20.0  # outside the entire clipped scene
    out = np.exp(cv.bilateralFilter(log_z, 5, 0.015, 2.1))
    out[~valid] = 0
    return out


def prune_near_conflicts(keep, depth, transforms, centers, median):
    """Veto unverified foreground only where two distinct views see through it.

    Missing data, a nearer occluder and the image border are all inconclusive.
    Use the closest of the four samples around a projection to protect silhouettes.
    """
    before = np.count_nonzero(keep)
    for i, cameras in enumerate(transforms):
        y, x = np.nonzero(keep[i])
        if not len(y) or len(cameras) < 2:
            continue
        z = depth[i, y, x]
        u, v = x.astype("f"), y.astype("f")
        conflicts = np.zeros(len(z), np.uint8)
        # Repeated views can contribute new pixels but only one vote per location.
        groups = {}
        separation = 0.004 * median
        for j in sorted(cameras):
            if np.linalg.norm(centers[i] - centers[j]) < separation:
                continue
            key = next(
                (
                    k
                    for k in groups
                    if np.linalg.norm(centers[k] - centers[j]) < separation
                ),
                j,
            )
            groups.setdefault(key, []).append(j)
        for group in groups.values():
            conflict = np.zeros(len(z), bool)
            for j in group:
                ids, through = _free_space(cameras[j], depth[j], u, v, z, median)
                conflict[ids] |= through
            conflicts += conflict
        bad = conflicts >= 2
        keep[i, y[bad], x[bad]] = False
    return int(before - np.count_nonzero(keep))


def _free_space(m, neighbor, u, v, z, median):
    h, w = neighbor.shape
    gain = m[2, 0] * u + m[2, 1] * v + m[2, 2]
    d = gain * z + m[2, 3]
    px, py = [
        ((r[0] * u + r[1] * v + r[2]) * z + r[3]) / np.maximum(d, 1e-7) for r in m[:2]
    ]
    ids = np.flatnonzero(
        (gain >= 0.25) & (d > 0) & (px >= 0) & (py >= 0) & (px < w - 1) & (py < h - 1)
    )
    a, b = py[ids].astype(int), px[ids].astype(int)
    obs = np.minimum(
        np.minimum(neighbor[a, b], neighbor[a + 1, b]),
        np.minimum(neighbor[a, b + 1], neighbor[a + 1, b + 1]),
    )
    return ids, obs > d[ids] + np.maximum(0.105 * d[ids], 0.09 * median)
