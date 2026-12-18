"""Client for the local/LAN Gradio 3D reconstruction service (Plan 1)."""

import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_ENDPOINT = os.environ.get("RECON_ENDPOINT", "http://127.0.0.1:7860")


def resolve_download_url(endpoint: str, html: str) -> str:
    """Extract and resolve a relative or absolute download link from Gradio export HTML."""
    match = re.search(r'href=["\']([^"\']+)["\']', html or "")
    if not match:
        raise RuntimeError(f"Export returned no download link: {(html or '')[:240]}")
    base = endpoint.rstrip("/") + "/"
    return urllib.parse.urljoin(base, match.group(1))


def normalize_pass_choice(dropdown_value):
    """Handle Gradio 6.x Dropdown update dicts or plain strings."""
    if isinstance(dropdown_value, dict):
        return dropdown_value.get("value")
    return dropdown_value


def run_service(
    video: Path,
    dest: Path,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    mode: str = "recon",
    fps: float = 0.8,
    max_steps: int = 8,
    max_keyframes: int = 200,
    token_budget: int = 1147968,
    accelerate: str = "auto",
    low_vram_offload: bool = False,
    mask_sky: bool = True,
    filter_edges: bool = True,
    export_colmap: bool = False,
) -> dict:
    """Upload a video to the Gradio service, run reconstruction, and download exports."""
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise RuntimeError(
            "gradio_client is required to talk to the reconstruction service "
            "(or pass --from-npz with an existing .npz export)."
        ) from exc

    mode_label = "SLAM（关键帧）" if mode == "slam" else "重建"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Disable automatic thumbnail downloads to avoid connection storms on large galleries.
    client = Client(endpoint, download_files=False)

    t_up = time.perf_counter()
    up_res = client.predict(
        files_in=None,
        video_in=handle_file(str(video.resolve(strict=True))),
        fps_in=float(fps),
        mode_in=mode_label,
        api_name="/_handle_uploads_ui_1",
    )
    upload_s = round(time.perf_counter() - t_up, 3)

    t_run = time.perf_counter()
    run_res = client.predict(
        mode_in=mode_label,
        max_steps_in=int(max_steps),
        decode_text_in="",
        stream_fps_in=30.0,
        token_budget_in=int(token_budget),
        max_keyframes_in=int(max_keyframes),
        keyframe_hz_in=0,
        min_keyframe_hz_in=0,
        memory_efficient_in=bool(low_vram_offload),
        show_cameras_in=True,
        mask_sky_in=bool(mask_sky),
        filter_black_in=False,
        filter_white_in=False,
        filter_edges_in=bool(filter_edges),
        decode_all_in=False,
        stretch_in=False,
        accelerate_in=accelerate,
        api_name="/_run_mode_ui",
    )
    run_s = round(time.perf_counter() - t_run, 3)
    pass_choice = normalize_pass_choice(run_res[2])

    exports = {}
    targets = [("npz", dest / "service_result.npz")]
    if export_colmap:
        targets.append(("colmap", dest / "service_colmap.zip"))

    t_exp = time.perf_counter()
    for fmt, out_path in targets:
        html = client.predict(
            pass_choice=pass_choice,
            export_format=fmt,
            frame_choice="全部",
            show_cameras=True,
            mask_sky=bool(mask_sky),
            filter_black=False,
            filter_white=False,
            filter_edges=bool(filter_edges),
            api_name="/export_result",
        )
        url = resolve_download_url(endpoint, html)
        urllib.request.urlretrieve(url, out_path)
        exports[fmt] = str(out_path)
    export_s = round(time.perf_counter() - t_exp, 3)

    return {
        "endpoint": endpoint,
        "mode": mode,
        "fps": fps,
        "pass_choice": pass_choice,
        "upload_log": str(up_res[1]),
        "run_log": str(run_res[1]),
        "upload_s": upload_s,
        "run_s": run_s,
        "export_s": export_s,
        "total_service_s": round(time.perf_counter() - t0, 3),
        "exports": exports,
    }
