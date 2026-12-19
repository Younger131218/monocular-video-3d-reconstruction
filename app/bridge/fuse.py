"""Fuse unified global cameras and depths from the reconstruction service into V3 cache format.

Supports three geometry routes while keeping Codex's app/sequence untouched:
  - neural: multi-view verified neural depth from service .npz -> TSDF
  - plane:  global poses from service -> V3 CUDA 160-level plane sweep -> TSDF
  - hybrid: V3 CUDA plane sweep depth on textured areas + multi-view verified neural depth in holes -> TSDF
"""

import json
import re
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
SEQ_DIR = APP_DIR / "sequence"
for _p in (str(APP_DIR), str(SEQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)

from base import o3  # noqa: E402
from bridge import bridge_quality  # noqa: E402
from plane import Sweep  # noqa: E402


def parse_frame_index(name: str):
    """Extract 0-based video frame index from service frame name like 'video_000038.png'."""
    match = re.search(r"(\d+)(?=\.[^.]+$|$)", str(name))
    return int(match.group(1)) if match else None


def sample_sharp_frames(
    video: Path,
    out_dir: Path,
    *,
    target_fps: float,
    max_frames: int = 180,
    max_side: int = 960,
) -> list[Path]:
    """Sequentially pick the sharpest frame per time window for long/large videos.

    Saves frames as video_{frame_idx:06d}.jpg so fuse_from_npz() maps every keyframe
    back to its exact 0-based original video frame without VFR seek drift.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv.VideoCapture(str(Path(video).resolve(strict=True)))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    try:
        fps_in = float(cap.get(cv.CAP_PROP_FPS) or 30.0)
        total_frames = int(round(cap.get(cv.CAP_PROP_FRAME_COUNT)))
        est_step = max(1, int(round(fps_in / max(target_fps, 0.05))))
        if total_frames > 0 and max_frames > 0:
            min_step_for_cap = max(1, (total_frames + max_frames - 1) // max_frames)
            step = max(est_step, min_step_for_cap)
        else:
            step = est_step

        probe_stride = max(1, step // 4)
        saved: list[Path] = []
        best_score = -1.0
        best_frame = None
        best_idx = 0
        idx = 0

        def flush_window():
            nonlocal best_score, best_frame, best_idx
            if best_frame is None:
                return
            h, w = best_frame.shape[:2]
            scale = min(1.0, max_side / float(max(h, w)))
            img = (
                cv.resize(
                    best_frame,
                    (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                    interpolation=cv.INTER_AREA,
                )
                if scale < 1.0
                else best_frame
            )
            p = out_dir / f"video_{best_idx:06d}.jpg"
            cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(p))
            saved.append(p)
            best_score = -1.0
            best_frame = None

        while cap.grab():
            if (idx % step) % probe_stride == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    small = cv.cvtColor(
                        cv.resize(frame, (256, 256), interpolation=cv.INTER_AREA),
                        cv.COLOR_BGR2GRAY,
                    )
                    score = float(cv.Laplacian(small, cv.CV_32F).var())
                    if score > best_score:
                        best_score = score
                        best_frame = frame
                        best_idx = idx
            idx += 1
            if idx % step == 0:
                flush_window()
                if max_frames > 0 and len(saved) >= max_frames:
                    break
        if best_frame is not None and (max_frames <= 0 or len(saved) < max_frames):
            flush_window()
    finally:
        cap.release()

    if len(saved) < 5:
        raise ValueError(f"Pre-sampling produced too few frames ({len(saved)})")
    return saved


def scale_intrinsics(K: np.ndarray, src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> np.ndarray:
    """Scale OpenCV pixel-center intrinsics from src (w, h) to dst (w, h)."""
    sw, sh = src_wh
    dw, dh = dst_wh
    sx = dw / float(sw)
    sy = dh / float(sh)
    out = np.array(K, dtype=np.float64, copy=True)
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 2] = (out[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (out[1, 2] + 0.5) * sy - 0.5
    return out


def even_target_size(w: int, h: int, max_side: int = 1280) -> tuple[int, int]:
    """Compute an even (w, h) so half-resolution depth aligns 2:1 with full-res images."""
    s = min(1.0, max_side / float(max(w, h)))
    tw = max(64, int(round(w * s)) // 2 * 2)
    th = max(64, int(round(h * s)) // 2 * 2)
    return tw, th


def inspect_npz(path: Path, video: Path | None = None) -> dict:
    """Validate a LoopMap NPZ export before fusion (safe allow_pickle=False)."""
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise ValueError("请选择有效的 LoopMap .npz 成果文件（PLY/OBJ/GLB 不能替代相机和深度数据）。")
    with np.load(path, allow_pickle=False) as data:
        required = {"depth", "images", "camera_to_world", "intrinsics", "frames"}
        missing = required - set(data.files)
        if missing:
            raise ValueError("NPZ 缺少必要字段: " + ", ".join(sorted(missing)))
        frames = data["frames"]
        n = len(frames)
        if frames.shape != (n,) or frames.dtype.kind not in ("U", "S") or n < 5:
            raise ValueError("frames 必须是一维字符串数组，且至少包含 5 帧。")
        poses = data["camera_to_world"]
        K = data["intrinsics"]
        if poses.shape != (n, 4, 4) or K.shape != (n, 3, 3):
            raise ValueError("相机矩阵形状不匹配，需要 N×4×4 camera_to_world 与 N×3×3 intrinsics。")
        if (
            not np.isfinite(poses).all()
            or not np.isfinite(K).all()
            or not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-3)
            or np.any(K[:, [0, 1], [0, 1]] <= 0)
            or np.any(np.abs(np.linalg.det(poses)) < 1e-6)
            or np.any(np.abs(np.linalg.det(K)) < 1e-6)
        ):
            raise ValueError("相机矩阵存在无效数值或退化矩阵，请重新导出。")
        depth = data["depth"]
        if depth.ndim != 3 or depth.shape[0] != n or min(depth.shape[1:]) < 16:
            raise ValueError("depth 应为 N×H×W 的深度数组。")
        h, w = int(depth.shape[1]), int(depth.shape[2])
        if any((not np.isfinite(d).all()) or np.count_nonzero(d > 0) < 50 for d in depth):
            raise ValueError("存在无效深度帧，请检查 NPZ 导出结果。")
        images = data["images"]
        if images.shape != (n, 3, h, w) or images.dtype.kind != "f":
            raise ValueError("images 应为 N×3×H×W 的浮点 RGB 数组，且与 depth 尺寸一致。")
        if not np.isfinite(images.min()) or images.min() < -0.001 or images.max() > 1.001:
            raise ValueError("images 的颜色值应在 [0, 1] 范围内。")
        if video is not None:
            names = [
                x.decode("utf-8", "replace") if isinstance(x, (bytes, np.bytes_)) else str(x)
                for x in frames
            ]
            indices = [parse_frame_index(x) for x in names]
            if None in indices or len(set(indices)) != n:
                raise ValueError("NPZ 帧号缺失或重复，无法与原视频精确对齐；请不填视频直接用 NPZ 内置图像。")
    return {
        "views": n,
        "size": [w, h],
        "input": path.name,
        "source": "video" if video is not None else "embedded",
    }


def extract_hd_frames(
    video: Path | None,
    frame_names: list[str],
    npz_images: np.ndarray,
    out_images: Path,
    max_side: int = 1280,
    strict_video_check: bool = False,
) -> tuple[list[str], tuple[int, int]]:
    """Sequentially decode exact original frames from video (avoiding VFR seek drift).

    Falls back to saving the RGB frames stored in the service .npz when no video is provided.
    """
    out_images.mkdir(parents=True, exist_ok=True)
    srv_h, srv_w = int(npz_images.shape[2]), int(npz_images.shape[3])

    wanted = {}
    if video is not None and video.is_file():
        for i, name in enumerate(frame_names):
            idx = parse_frame_index(name)
            if idx is not None and idx not in wanted:
                wanted[idx] = i

    saved_names = [f"{i:06d}.jpg" for i in range(len(frame_names))]
    decoded = {}
    target_wh = None

    if wanted:
        cap = cv.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        try:
            vw = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
            vh = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
            if vw > 0 and vh > 0:
                target_wh = even_target_size(vw, vh, max_side=max_side)
            max_idx = max(wanted)
            cur = 0
            while cur <= max_idx and cap.grab():
                if cur in wanted:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        if target_wh is None:
                            target_wh = even_target_size(
                                frame.shape[1], frame.shape[0], max_side=max_side
                            )
                        if (frame.shape[1], frame.shape[0]) != target_wh:
                            frame = cv.resize(
                                frame, target_wh, interpolation=cv.INTER_AREA
                            )
                        slot = wanted[cur]
                        cv.imencode(
                            ".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 95]
                        )[1].tofile(str(out_images / saved_names[slot]))
                        decoded[slot] = True
                cur += 1
        finally:
            cap.release()

    if strict_video_check and video is not None and len(decoded) != len(frame_names):
        raise ValueError(
            f"原视频缺失部分帧号（期望 {len(frame_names)} 帧，仅解码 {len(decoded)} 帧），请检查视频或仅用 NPZ 重试。"
        )

    if target_wh is None:
        target_wh = even_target_size(srv_w * 2, srv_h * 2, max_side=max_side)

    for i in range(len(frame_names)):
        if i in decoded:
            continue
        rgb = np.clip(npz_images[i].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        if (bgr.shape[1], bgr.shape[0]) != target_wh:
            bgr = cv.resize(bgr, target_wh, interpolation=cv.INTER_CUBIC)
        cv.imencode(".jpg", bgr, [cv.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
            str(out_images / saved_names[i])
        )

    if strict_video_check and video is not None and decoded:
        errors = []
        for i, name in enumerate(saved_names):
            frame = cv.imdecode(np.fromfile(out_images / name, dtype=np.uint8), cv.IMREAD_COLOR)
            small = cv.resize(frame, (64, 48), interpolation=cv.INTER_AREA)[:, :, ::-1]
            ref = cv.resize(npz_images[i].transpose(1, 2, 0), (64, 48), interpolation=cv.INTER_AREA) * 255.0
            errors.append(float(np.abs(small.astype(np.float32) - ref).mean()))
        if float(np.median(errors)) > 18.0 or float(np.percentile(errors, 90)) > 35.0:
            raise ValueError(
                f"原视频与 NPZ 画面差异过大（中位差 {np.median(errors):.1f}，P90 {np.percentile(errors, 90):.1f}），"
                "请确认选择了对应的原始视频，或不填视频仅使用 NPZ 内置图像。"
            )

    return saved_names, target_wh


def filter_depth_edges(depth: np.ndarray, rel_grad_thresh: float = 0.08) -> np.ndarray:
    """Zero out silhouette/flying depth pixels where local log-depth jumps abruptly."""
    z = depth.astype(np.float32, copy=True)
    valid = np.isfinite(z) & (z > 1e-4)
    if not valid.any():
        return np.zeros_like(z)
    logz = np.where(valid, np.log(np.maximum(z, 1e-4)), 0.0)
    gx = np.abs(cv.Sobel(logz, cv.CV_32F, 1, 0, ksize=3)) * 0.125
    gy = np.abs(cv.Sobel(logz, cv.CV_32F, 0, 1, ksize=3)) * 0.125
    grad = np.hypot(gx, gy)
    edge = grad > rel_grad_thresh
    # Dilate 1px around sharp jumps to strip interpolated boundary pixels.
    edge = cv.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    z[(~valid) | edge] = 0.0
    return z


def select_geometric_neighbors(
    centers: np.ndarray,
    forwards: np.ndarray,
    medians: np.ndarray,
    max_neighbors: int = 14,
    window: int = 24,
) -> list[list[int]]:
    """Select well-conditioned neighbor views using 3D pose geometry only.

    Works even when COLMAP/NPZ exports do not contain multi-view SIFT tracks
    (e.g. mean_track_length == 1 from feed-forward neural reconstruction).
    """
    n = len(centers)
    neighbors = []
    for i in range(n):
        candidates = {}
        # Check both temporal window and any spatial loop-closure neighbors.
        dists = np.linalg.norm(centers - centers[i], axis=1)
        ratios = dists / max(1e-6, float(medians[i]))
        angles = forwards @ forwards[i]
        spatial = np.flatnonzero((ratios >= 0.008) & (ratios <= 0.65) & (angles >= 0.55))
        for j in spatial:
            j = int(j)
            if j == i:
                continue
            ratio = float(ratios[j])
            angle = float(angles[j])
            dt = abs(i - j)
            temp_bonus = 1.0 if dt <= window else 0.72
            score = temp_bonus * np.exp(
                -0.95 * abs(np.log(ratio / 0.095))
                - 3.2 * (1.0 - angle)
                - 0.004 * min(dt, 60)
            )
            candidates[j] = float(score)
        order = []
        while candidates and len(order) < max_neighbors:
            j = max(candidates, key=candidates.get)
            order.append(j)
            del candidates[j]
            if len(order) < 4:
                for k in list(candidates):
                    if (k - i) * (j - i) > 0:
                        candidates[k] *= 0.60
        neighbors.append(order)
    return neighbors


def build_transforms(
    K_half: list[np.ndarray], w2c: list[np.ndarray], neighbors: list[list[int]]
) -> list[dict[int, np.ndarray]]:
    """Build 3x4 homography-like projection matrices for plane.ptx cost & agree kernels."""
    transforms = []
    inv_k = [np.linalg.inv(k) for k in K_half]
    inv_t = [np.linalg.inv(t) for t in w2c]
    for i, js in enumerate(neighbors):
        tr = {}
        for j in js:
            q = K_half[j] @ (w2c[j] @ inv_t[i])[:3]
            q[:, :3] = q[:, :3] @ inv_k[i]
            tr[j] = q.astype(np.float32)
        transforms.append(tr)
    return transforms


def run_cuda_agree(
    depth_stack: np.ndarray,
    neighbors: list[list[int]],
    transforms: list[dict[int, np.ndarray]],
    median: float,
    tol_scale: float = 0.032,
    required_min: int | None = None,
) -> np.ndarray:
    """Run Codex's precompiled plane.ptx `agree` kernel to enforce multi-view depth consistency."""
    import ctypes as c

    n, h, w = depth_stack.shape
    raw = np.ascontiguousarray(depth_stack, dtype=np.float32)
    gpu = Sweep()
    try:
        d_in = gpu.mem(raw.nbytes)
        d_out = gpu.mem(raw.nbytes)
        mat = gpu.mem(13 * 4 * 32)
        gpu.write(d_in, raw)
        gpu.call("cuMemsetD8_v2", d_out, 0, c.c_size_t(raw.nbytes))
        grid = ((w + 31) // 32, (h + 7) // 8)
        for i, js in enumerate(neighbors):
            if not js:
                continue
            ms = np.stack([np.r_[transforms[i][j].ravel(), j] for j in js]).astype("f")
            gpu.write(mat, ms)
            if required_min is not None:
                req = int(required_min)
            else:
                req = 2 if len(js) >= 6 else 1
            gpu.launch(
                gpu.agree,
                grid,
                (32, 8),
                d_in,
                mat,
                d_out,
                c.c_int(w),
                c.c_int(h),
                c.c_int(i),
                c.c_int(len(js)),
                c.c_float(float(tol_scale * median)),
                c.c_int(req),
            )
        clean = gpu.get(d_out, raw.size).view("f").reshape(raw.shape)
    finally:
        gpu.close()
    return clean


def mask_bright_sky(rgb_half: np.ndarray, depth_half: np.ndarray, global_median: float) -> np.ndarray:
    """Suppress distant sky pixels (bright/low-saturation or blue tint with far depth)."""
    z = depth_half.copy()
    r = rgb_half[:, :, 0].astype(np.float32)
    g = rgb_half[:, :, 1].astype(np.float32)
    b = rgb_half[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    blue_dom = (b > r + 10.0) & (b > g - 4.0) & (luma > 155.0)
    overexposed_far = (luma > 228.0) & (z > global_median * 1.45)
    sky = (blue_dom & (z > global_median * 1.15)) | overexposed_far
    # Only apply sky suppression in the upper 70% of the image so bright ground tiles are kept.
    h = z.shape[0]
    sky[int(h * 0.70) :, :] = False
    z[sky] = 0.0
    return z


def fuse_from_npz(
    npz_path: Path,
    job: Path,
    *,
    video: Path | None = None,
    geometry_mode: str = "neural",
    grid_res: int = 240,
    max_faces: int = 400000,
    max_side: int = 1280,
    edge_thresh: float = 0.11,
    max_depth_mult: float = 3.4,
    strict_video_check: bool = False,
    optimize: bool = False,
) -> dict:
    """Convert service .npz (+ optional original video) into V3 dense cache ready for photoobj.texture()."""
    if geometry_mode not in ("neural", "plane", "hybrid"):
        raise ValueError(f"Unsupported geometry_mode: {geometry_mode}")

    t0 = time.perf_counter()
    with np.load(npz_path, allow_pickle=False) as data:
        npz_images = data["images"]
        frame_names = [
            re.sub(
                r"^b'(.*)'$",
                r"\1",
                x.decode("utf-8", "replace") if isinstance(x, (bytes, np.bytes_)) else str(x),
            )
            for x in data["frames"]
        ]
        c2w = data["camera_to_world"].astype(np.float64)
        intrinsics = data["intrinsics"].astype(np.float64)
        neural_depth = data["depth"].astype(np.float32)

    n = len(frame_names)
    if n < 5:
        raise ValueError(f"Need at least 5 views for fusion, got {n}")

    quality = {}
    if optimize:
        bridge_quality.check_cameras(intrinsics, c2w)
        scale, origin = bridge_quality.normalize_scene(neural_depth, c2w)
        quality.update(source_units_per_unit=scale, source_origin=origin.tolist())

    srv_h, srv_w = int(neural_depth.shape[1]), int(neural_depth.shape[2])
    img_dir = job / "images"
    saved_names, (W, H) = extract_hd_frames(
        video,
        frame_names,
        npz_images,
        img_dir,
        max_side=max_side,
        strict_video_check=strict_video_check,
    )
    dh, dw = H // 2, W // 2
    t_extract = time.perf_counter()

    # Build V3-compatible poses.json (full-res OpenCV pixel-center intrinsics, D=0 pinhole).
    poses = []
    K_half = []
    w2c_list = []
    centers = []
    forwards = []
    medians = []
    bounds = []
    cols_half = []
    gray_half = []
    neural_half = np.zeros((n, dh, dw), dtype=np.float32)

    for i in range(n):
        K_full = scale_intrinsics(intrinsics[i], (srv_w, srv_h), (W, H))
        if not optimize:
            f_iso = float(np.sqrt(K_full[0, 0] * K_full[1, 1]))
            K_full[0, 0] = f_iso
            K_full[1, 1] = f_iso

        K_h = K_full.copy()
        K_h[:2] *= 0.5
        K_h[:2, 2] -= 0.25
        K_half.append(K_h)

        T = np.linalg.inv(c2w[i])
        w2c_list.append(T)
        centers.append(c2w[i, :3, 3])
        forwards.append(T[2, :3])

        if optimize:
            d_clean = bridge_quality.supported_depth(neural_depth[i], edge_thresh)
            d_half = cv.resize(d_clean, (dw, dh), interpolation=cv.INTER_NEAREST_EXACT)
        else:
            d_clean = filter_depth_edges(neural_depth[i], rel_grad_thresh=edge_thresh)
            d_half = cv.resize(d_clean, (dw, dh), interpolation=cv.INTER_NEAREST)
        pos_d = d_half[d_half > 1e-4]
        if len(pos_d) < 50:
            pos_d = neural_depth[i][neural_depth[i] > (0 if optimize else 1e-4)]
        med_i = float(np.median(pos_d)) if len(pos_d) else 1.0
        medians.append(med_i)
        lo_i = max(med_i * 0.12, float(np.percentile(pos_d, 1)) * 0.72)
        hi_i = min(med_i * 3.5, float(np.percentile(pos_d, 97)) * 1.25)
        bounds.append((lo_i, max(lo_i * 1.5, hi_i)))
        neural_half[i] = d_half

        im_full = cv.imdecode(
            np.fromfile(img_dir / saved_names[i], dtype=np.uint8),
            cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION,
        )
        im_half = cv.resize(
            cv.GaussianBlur(im_full, (3, 3), 0.72),
            (dw, dh),
            interpolation=cv.INTER_AREA,
        )
        cols_half.append(cv.cvtColor(im_half, cv.COLOR_BGR2RGB))
        g = cv.cvtColor(im_half, cv.COLOR_BGR2GRAY).astype("f")
        diff = g - cv.blur(g, (11, 11))
        var = cv.blur(diff * diff, (9, 9))
        gray_half.append(
            np.clip(92 + g * 0.29 + 34 * diff / np.sqrt(49 + var), 5, 250).astype(
                "uint8"
            )
        )

        poses.append(
            {
                "name": saved_names[i],
                "original": frame_names[i],
                "K": K_full.tolist(),
                "D": [0.0, 0.0, 0.0, 0.0, 0.0],
                "T": T.tolist(),
            }
        )

    centers_arr = np.asarray(centers, dtype=np.float64)
    del neural_depth, npz_images
    forwards_arr = np.asarray(forwards, dtype=np.float64)
    medians_arr = np.asarray(medians, dtype=np.float64)
    median = float(np.median(medians_arr))
    if not (median > 0 and np.isfinite(median)):
        raise ValueError("Unstable global scene scale")

    # Anchor far/near clip and sky suppression to global scene median so downward-looking
    # ground frames do not clip valid mid-range background structures.
    far_clip = median * max_depth_mult
    near_clip = median * 0.055
    for i in range(n):
        dh_i = mask_bright_sky(cols_half[i], neural_half[i], median)
        dh_i[(dh_i > far_clip) | (dh_i < near_clip)] = 0.0
        neural_half[i] = dh_i

    neighbors = select_geometric_neighbors(centers_arr, forwards_arr, medians_arr)
    transforms = build_transforms(K_half, w2c_list, neighbors)

    t_depth0 = time.perf_counter()
    neural_verified = None
    mvs_depth = None

    if geometry_mode in ("neural", "hybrid"):
        # Globally refined neural depth already agrees across passes; use soft multi-view
        # verification (req=1) and preserve near-field walking ground that quickly exits
        # neighbor FOVs (true free-space conflicts are still pruned later by clean_geometry).
        agreed = run_cuda_agree(
            neural_half,
            neighbors,
            transforms,
            median,
            tol_scale=0.075,
            required_min=1,
        )
        near_keep = (agreed <= 0) & (neural_half > near_clip) & (neural_half < median * 0.95)
        if optimize:
            quality["near_candidates"] = int(np.count_nonzero(near_keep))
            quality["near_vetoed"] = bridge_quality.prune_near_conflicts(
                near_keep, neural_half, transforms, centers_arr, median
            )
        neural_verified = np.where(near_keep, neural_half, agreed)
        del near_keep, agreed

    if geometry_mode in ("plane", "hybrid"):
        gpu = Sweep()
        try:
            mvs_depth = gpu.compute(gray_half, neighbors, transforms, bounds, median)
        finally:
            gpu.close()

    if geometry_mode == "neural":
        z_final = neural_verified
        fill_ratio = 1.0
    elif geometry_mode == "plane":
        z_final = mvs_depth
        fill_ratio = 0.0
    else:
        # Hybrid: prefer sharp MVS depth where supported; align per-view neural scale to MVS
        # on overlapping pixels before filling weak-texture holes to avoid step seams.
        z_final = mvs_depth.copy()
        filled_total = 0
        mvs_total = int(np.count_nonzero(mvs_depth > 0))
        for i in range(n):
            mv = mvs_depth[i]
            nv = neural_verified[i]
            both = (mv > 1e-4) & (nv > 1e-4)
            scale_i = 1.0
            if np.count_nonzero(both) >= 200:
                ratio = mv[both] / nv[both]
                s_med = float(np.median(ratio))
                if 0.85 <= s_med <= 1.18:
                    scale_i = s_med
            hole = (mv <= 0) & (nv > 0)
            if np.any(hole):
                z_final[i, hole] = nv[hole] * scale_i
                filled_total += int(np.count_nonzero(hole))
        fill_ratio = round(filled_total / max(1, mvs_total + filled_total), 4)

    t_depth1 = time.perf_counter()

    # TSDF integration across the entire unified global scene.
    o = o3()
    scene_span = float(np.max(centers_arr.max(0) - centers_arr.min(0)) + 2.0 * median)
    cell = max(median / float(grid_res), scene_span / 1400.0)
    vol = o.pipelines.integration.ScalableTSDFVolume(
        voxel_length=cell,
        sdf_trunc=cell * 4.5,
        color_type=o.pipelines.integration.TSDFVolumeColorType.RGB8,
        volume_unit_resolution=12 if optimize else 16,
        depth_sampling_stride=3,
    )

    good = []
    for i in range(n):
        if not median * 0.08 < medians[i] < median * 6.0:
            continue
        if optimize:
            dep = bridge_quality.smooth_depth(z_final[i])
            # Distant isolated matches can allocate entire empty TSDF blocks.
            support = cv.boxFilter((dep > 0).astype("uint8"), -1, (3, 3), normalize=False)
            dep[(dep > 1.5 * median) & (support < 5)] = 0
        else:
            dep = cv.medianBlur(z_final[i], 5)
            dep = cv.bilateralFilter(dep, 5, float(0.015 * median), 2.1)
        dep[(dep > median * max_depth_mult) | (dep < median * 0.055)] = 0.0
        if np.count_nonzero(dep) < 0.025 * dep.size:
            continue
        good.append(i)
        image = o.geometry.RGBDImage.create_from_color_and_depth(
            o.geometry.Image(np.ascontiguousarray(cols_half[i], dtype=np.uint8)),
            o.geometry.Image(np.ascontiguousarray(dep, dtype=np.float32)),
            depth_scale=1.0,
            depth_trunc=float(median * (max_depth_mult + 0.2)),
            convert_rgb_to_intensity=False,
        )
        K = K_half[i]
        cam = o.camera.PinholeCameraIntrinsic(dw, dh, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        vol.integrate(image, cam, w2c_list[i])

    if len(good) < 4:
        raise ValueError(f"Too few consistent depth views ({len(good)})")

    mesh = vol.extract_triangle_mesh()
    del vol
    if len(mesh.triangles) < 100:
        raise ValueError("No connected surfaces extracted from TSDF")

    labels, counts, _ = mesh.cluster_connected_triangles()
    counts_arr = np.asarray(counts)
    mesh.remove_triangles_by_mask(
        counts_arr[np.asarray(labels)] < max(24, min(int(counts_arr.max()) * 0.0007, 90))
    )
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_vertex_clustering(
            voxel_size=cell * max(1.18, (len(mesh.triangles) / (max_faces * 0.92)) ** 0.5)
        )
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh = mesh.filter_smooth_taubin(3)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    v, norm, col, f = [
        np.asarray(item)
        for item in (
            mesh.vertices,
            mesh.vertex_normals,
            mesh.vertex_colors,
            mesh.triangles,
        )
    ]
    clean = (
        np.isfinite(v).all(1)
        & np.isfinite(norm).all(1)
        & (np.linalg.norm(norm, axis=1) > 0.99)
        & np.isfinite(col).all(1)
    )
    f = f[clean[f].all(1)]
    if len(f) < 100:
        raise ValueError("No reliable triangles after cleanup")

    # Upright Z-up frame matching V3 convention.
    arr = np.array([w2c_list[i] for i in good])
    Z = -np.median(arr[:, 1, :3], axis=0)
    if optimize and np.linalg.norm(Z) < 1e-6:
        Z = -arr[len(arr) // 2, 1, :3]
    Z /= np.linalg.norm(Z)
    X = arr[len(arr) // 2, 0, :3]
    X -= Z * (Z @ X)
    if optimize and np.linalg.norm(X) < 1e-6:
        X = np.cross(Z, np.eye(3)[np.argmin(np.abs(Z))])
    X /= np.linalg.norm(X)
    B = np.stack([X, np.cross(Z, X), Z])

    cache = job / "sweep" / "dense" / "00_0"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "poses.json").write_text(json.dumps(poses), encoding="utf-8")
    (job / "index.json").write_text(
        json.dumps({saved_names[i]: frame_names[i] for i in range(n)}, indent=1),
        encoding="utf-8",
    )
    np.savez(
        cache / "mesh.npz",
        v=v.astype("f"),
        n=norm.astype("f"),
        c=col.astype("f"),
        f=f.astype("i"),
        B=B,
        good=np.array(good, dtype=np.int32),
        cell=np.float32(cell),
    )
    np.save(cache / "depth.npy", z_final.astype("float16"))
    if optimize:
        quality["source_from_obj"] = bridge_quality.source_from_obj(
            scale, origin, v.astype("f"), B
        ).tolist()
        (cache / "scale.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    return {
        **({"quality": quality} if optimize else {}),
        "geometry_mode": geometry_mode,
        "views": n,
        "depth_views": len(good),
        "working_size": [W, H],
        "depth_size": [dw, dh],
        "cell": round(float(cell), 6),
        "median_depth": round(median, 4),
        "faces_before_texture": int(len(f)),
        "neural_hole_fill_ratio": fill_ratio,
        "extract_s": round(t_extract - t0, 3),
        "depth_s": round(t_depth1 - t_depth0, 3),
        "tsdf_s": round(time.perf_counter() - t_depth1, 3),
    }
