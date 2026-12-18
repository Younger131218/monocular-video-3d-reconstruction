"""Video metadata inspection and dynamic parameter auto-tuning for Plan 1 bridge."""

import math
import urllib.parse
from pathlib import Path

import cv2 as cv


def inspect_video(video: Path) -> dict:
    """Read video resolution, FPS, frame count, and duration locally via OpenCV FFmpeg."""
    path = Path(video).resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot decode video file: {path}")
    try:
        width = int(round(cap.get(cv.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv.CAP_PROP_FPS) or 30.0)
        frames = int(round(cap.get(cv.CAP_PROP_FRAME_COUNT)))
        if width <= 0 or height <= 0:
            ok, im = cap.read()
            if not ok or im is None:
                raise ValueError(f"Video contains no readable frames: {path}")
            height, width = im.shape[:2]
        if frames <= 0:
            # Fallback for containers missing frame count metadata.
            frames = int(round(fps * 30.0))
        duration_s = frames / max(fps, 1e-3)
    finally:
        cap.release()
    return {
        "name": path.name,
        "size_mb": round(path.stat().st_size / 1e6, 2),
        "width": width,
        "height": height,
        "orientation": "landscape" if width > height else "portrait",
        "fps_input": round(fps, 3),
        "frames": frames,
        "duration_s": round(duration_s, 2),
    }


def is_local_endpoint(endpoint: str) -> bool:
    """Return True if endpoint targets the local machine (127.0.0.1 / localhost)."""
    host = (urllib.parse.urlparse(endpoint).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def auto_tune_params(
    video_info: dict,
    gpu_vram: dict,
    endpoint: str,
) -> dict:
    """Dynamically select optimal Plan 1 bridge parameters for the given video and hardware.

    Goals:
      - Keep sampled frames in the sweet spot (~80..170 frames) for LoopMap quality & speed.
      - Allocate enough 4K atlases so ~100% of sampled keyframes get direct HD photo projection.
      - Protect single-GPU co-located offline laptops (<=10 GB VRAM) from OOM with low-vram mode.
    """
    duration = max(1.0, float(video_info["duration_s"]))
    total_vram = float(gpu_vram.get("total_mib", 8192.0))
    free_vram = float(gpu_vram.get("free_mib", total_vram))
    local_srv = is_local_endpoint(endpoint)

    reasons = []
    if duration <= 35.0:
        service_mode = "recon"
        target_frames = min(90, max(24, int(round(duration * 2.5))))
        fps = round(min(3.0, max(1.2, target_frames / duration)), 2)
        grid = 220
        max_faces = 320000
        reasons.append(f"短视频({duration:.0f}s): 提高抽帧率至 {fps} fps 保证充分视差")
    elif duration <= 120.0:
        service_mode = "recon"
        target_frames = 140
        fps = round(min(2.0, max(0.95, target_frames / duration)), 2)
        grid = 240
        max_faces = 380000
        reasons.append(f"中长视频({duration:.0f}s): 抽帧 {fps} fps (~{int(round(duration * fps))} 帧) 兼顾精度与速度")
    elif duration <= 300.0:
        service_mode = "recon"
        target_frames = 165
        fps = round(min(1.1, max(0.55, target_frames / duration)), 2)
        grid = 240
        max_faces = 400000
        reasons.append(f"长视频({duration:.0f}s): 抽帧 {fps} fps (~{int(round(duration * fps))} 帧) 贴合最佳覆盖区间")
    else:
        # Very long sequences (>5 min): target ~175 sharpest frames via local pre-sampling,
        # bypassing LoopMap's 0.5 fps video slider minimum and avoiding full-video server decode.
        service_mode = "recon"
        target_frames = 175
        fps = round(max(0.10, target_frames / duration), 2)
        grid = 250
        max_faces = 420000
        reasons.append(
            f"超长视频({duration:.0f}s): 自动切换本地清晰帧预抽样（目标 ~{target_frames} 帧，等效 {fps} fps），绕过服务端 0.5 fps 下限"
        )

    size_mb = float(video_info.get("size_mb", 0.0))
    pre_sample = (fps < 0.5) or (size_mb > 220.0)
    if pre_sample and fps >= 0.5:
        reasons.append(f"视频体积较大({size_mb:.0f} MB): 启用本地清晰帧预抽样以减少传输与服务端解码耗时")
    if not pre_sample:
        fps = round(min(10.0, max(0.5, fps)), 2)

    est_frames = min(180, max(8, int(round(duration * fps))))
    max_atlases = min(8, max(1, math.ceil(est_frames / 28)))
    reasons.append(f"按估算 {est_frames} 帧自动分配 {max_atlases} 张 4K 图集（每张 28 帧，避免局部退回顶点色）")

    low_vram = local_srv and (total_vram <= 10240.0 or free_vram < 4500.0)
    accelerate = "low_vram" if low_vram else "auto"
    if low_vram:
        reasons.append(
            f"检测到本机同跑且显存 {free_vram:.0f}/{total_vram:.0f} MiB: 自动开启 --low-vram 防止与 LoopMap 抢显存"
        )
    else:
        reasons.append(f"加速预设采用 {accelerate}（本机剩余显存 {free_vram:.0f} MiB）")

    return {
        "service_mode": service_mode,
        "geometry": "neural",
        "fps": fps,
        "pre_sample": pre_sample,
        "max_frames": est_frames,
        "max_steps": 8,
        "accelerate": accelerate,
        "low_vram_offload": low_vram,
        "low_vram": low_vram,
        "grid": grid,
        "max_faces": max_faces,
        "max_atlases": max_atlases,
        "estimated_frames": est_frames,
        "reasons": reasons,
    }
