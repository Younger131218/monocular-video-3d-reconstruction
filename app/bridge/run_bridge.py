"""Plan 1 entrypoint: Neural global reconstruction service -> V3 CUDA mesh & multi-atlas 4K OBJ pipeline.

Produces a SINGLE unified OBJ + MTL + PNG scene without breaking long videos into disconnected segments.
Does not modify Codex's app/sequence files.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Enforce strict offline defaults before importing any modules.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("PIP_NO_INDEX", "1")
os.environ.setdefault("PYTHONNOUSERSITE", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

APP_DIR = Path(__file__).resolve().parents[1]
SEQ_DIR = APP_DIR / "sequence"
for _p in (str(APP_DIR), str(SEQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)

from client import DEFAULT_ENDPOINT, SLIDER_FPS_MIN, run_service  # noqa: E402
from fuse import fuse_from_npz, sample_sharp_frames  # noqa: E402
from offline_check import query_gpu_vram  # noqa: E402
from texturing import texture_multi_atlas  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input monocular video path")
    parser.add_argument("job", type=Path, help="Fresh output job directory")
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"Local/LAN Gradio service URL (default: {DEFAULT_ENDPOINT})",
    )
    parser.add_argument(
        "--from-npz",
        type=Path,
        default=None,
        help="Reuse an existing service .npz export offline without calling the server",
    )
    parser.add_argument(
        "--service-mode",
        choices=("recon", "slam"),
        default="recon",
        help="Reconstruction service mode when calling --endpoint",
    )
    parser.add_argument(
        "--geometry",
        choices=("neural", "plane", "hybrid"),
        default="neural",
        help="Geometry backend: neural (1B), plane (1A V3 CUDA MVS), or hybrid (MVS + aligned neural fill)",
    )
    parser.add_argument("--fps", type=float, default=0.8, help="Target video sampling FPS")
    parser.add_argument(
        "--pre-sample",
        action="store_true",
        help="Locally extract sharpest frames and upload as images (auto-enabled when fps < 0.5)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=180,
        help="Maximum frames when local pre-sampling is active",
    )
    parser.add_argument("--max-steps", type=int, default=8, help="Iterative refinement steps K_max")
    parser.add_argument(
        "--accelerate",
        choices=("auto", "balanced", "sparse", "low_vram", "off"),
        default="auto",
    )
    parser.add_argument("--low-vram-offload", action="store_true")
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Preset for co-located single-GPU offline deployment with LoopMap (sets accelerate=low_vram + offload)",
    )
    parser.add_argument("--grid", type=int, default=240, help="TSDF voxel resolution divisor")
    parser.add_argument("--max-faces", type=int, default=400000, help="Triangle cap before texturing")
    parser.add_argument(
        "--max-atlases",
        type=int,
        default=6,
        help="Max 4K photo atlases (28 photos per atlas; default 6 = up to 168 HD photos)",
    )
    args = parser.parse_args()

    if not __debug__:
        parser.error("Run without -O so OBJ validation assertions remain active")
    src = args.video.resolve(strict=True)
    if not src.is_file():
        parser.error("Input must be an existing video file")
    job = args.job.resolve()
    if job.exists():
        parser.error("Use a fresh output directory")
    job.mkdir(parents=True, exist_ok=False)

    if args.low_vram:
        args.accelerate = "low_vram"
        args.low_vram_offload = True

    t0 = time.perf_counter()
    report = {
        "pipeline": "plan1_recon_bridge",
        "geometry": args.geometry,
        "max_atlases": args.max_atlases,
        "gpu_vram_start": query_gpu_vram(),
        "status": "running",
    }

    def save():
        report["elapsed_s"] = round(time.perf_counter() - t0, 3)
        (job / "bridge_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    try:
        if args.from_npz is not None:
            npz_path = args.from_npz.resolve(strict=True)
            report["service"] = {"reused_npz": npz_path.name}
        else:
            sampled_paths = None
            if args.pre_sample or (args.service_mode == "recon" and args.fps < SLIDER_FPS_MIN):
                print(
                    f">> Pre-sampling up to {args.max_frames} sharpest frames locally (target {args.fps} fps)...",
                    flush=True,
                )
                sampled_paths = sample_sharp_frames(
                    src,
                    job / "service" / "presampled",
                    target_fps=args.fps,
                    max_frames=args.max_frames,
                )
            svc = run_service(
                src,
                job / "service",
                endpoint=args.endpoint,
                mode=args.service_mode,
                fps=args.fps,
                max_steps=args.max_steps,
                accelerate=args.accelerate,
                low_vram_offload=args.low_vram_offload,
                pre_sampled_paths=sampled_paths,
            )
            report["service"] = {
                k: v for k, v in svc.items() if k not in ("exports",)
            }
            npz_path = Path(svc["exports"]["npz"])
        save()

        print(f">> Fusing unified geometry ({args.geometry})...", flush=True)
        report["fusion"] = fuse_from_npz(
            npz_path,
            job,
            video=src,
            geometry_mode=args.geometry,
            grid_res=args.grid,
            max_faces=args.max_faces,
        )
        save()

        print(
            f">> Running multi-atlas CUDA texture projection (max_atlases={args.max_atlases}) & OBJ validation...",
            flush=True,
        )
        t_tex = time.perf_counter()
        cache = job / "sweep" / "dense" / "00_0"
        baked = job / "baked" / "00_0"
        meta = texture_multi_atlas(
            job, cache, baked, max_atlases=args.max_atlases
        )
        meta["texture_s"] = round(time.perf_counter() - t_tex, 3)
        report["texture"] = meta
        report["model_obj"] = "baked/00_0/Model/roof.obj"
        report["groups"] = 1
        report["status"] = "completed"
        save()
        print("COMPLETED:", json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
