"""Plan 1 entrypoint: Neural global reconstruction service / LoopMap NPZ ->
CUDA/CPU mesh fusion & multi-atlas 4K OBJ pipeline, with optional integrated
Stage 2 (texture_lab review) and Stage 3 (depth-supported hole repair & audit).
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

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
SEQ_DIR = APP_DIR / "sequence"
for _p in (str(BRIDGE_DIR), str(APP_DIR), str(SEQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)

from client import DEFAULT_ENDPOINT, SLIDER_FPS_MIN, run_service  # noqa: E402
from fuse import fuse_from_npz, inspect_npz, sample_sharp_frames  # noqa: E402
from offline_check import query_gpu_vram  # noqa: E402
from postprocess import configure_compute_backend, run_postprocess  # noqa: E402
from texturing import texture_multi_atlas  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=None,
        help="Input monocular video path (optional when --from-npz is used without video)",
    )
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
        help="Reuse an existing LoopMap .npz export offline without calling the server",
    )
    parser.add_argument(
        "--video-file",
        type=Path,
        default=None,
        help="Explicit original video path when using --from-npz",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute backend for depth agreement & texture refinement (default: auto CUDA with CPU fallback)",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Normalize scene scale, protect thin foreground and use occlusion-aware photo labels",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick preset (grid=115, max_faces=75000, max_atlases=2, max_side=640)",
    )
    parser.add_argument(
        "--strict-video-check",
        action="store_true",
        help="Verify frame count and pixel-level alignment between --from-npz and original video",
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
    parser.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="Max working image side length in pixels (default: 1280)",
    )
    # Opt-in integrated Codex Stage 2 & Stage 3 post-processing flags (default OFF per INTEGRATION.md)
    parser.add_argument(
        "--postprocess",
        action="store_true",
        help="Enable integrated Stage 2 (texture_lab review) + Stage 3 (geometry hole repair & audit) into sibling dir",
    )
    parser.add_argument(
        "--refine-texture",
        action="store_true",
        help="Enable Stage 2 texture_lab/review.py (seams) post-processing",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Include full-resolution packing comparison (--native) during Stage 2 texture review",
    )
    parser.add_argument(
        "--repair-geometry",
        action="store_true",
        help="Enable Stage 3 texture_lab/repair.py + check_geometry.py hole repair",
    )
    parser.add_argument(
        "--postprocess-dir",
        type=Path,
        default=None,
        help="Optional fresh output directory outside job for Stage 2/3 post-processing & report.html",
    )
    args = parser.parse_args()

    if not __debug__:
        parser.error("Run without -O so OBJ validation assertions remain active")

    # Resolve positional ambiguity when called as: run_bridge.py <job> --from-npz <file>
    video_arg = args.video_file or args.video
    src = None
    if video_arg is not None:
        src = video_arg.resolve(strict=True)
        if not src.is_file():
            parser.error("Input video must be an existing file")

    if args.from_npz is None and src is None:
        parser.error("Provide a video file or --from-npz <service_result.npz>")

    job = args.job.resolve()
    if job.exists():
        parser.error("Use a fresh output directory")

    if args.quick:
        args.grid = 115
        args.max_faces = 75000
        args.max_atlases = 2
        args.max_side = 640

    if args.low_vram:
        args.accelerate = "low_vram"
        args.low_vram_offload = True

    actual_backend = configure_compute_backend(args.backend)
    if actual_backend == "cpu" and args.geometry in ("plane", "hybrid"):
        print(
            f"[提示] 当前为 CPU 回退后端，geometry={args.geometry} 自动切换为 neural 模式。",
            flush=True,
        )
        args.geometry = "neural"

    job.mkdir(parents=True, exist_ok=False)

    t0 = time.perf_counter()
    report = {
        "pipeline": "plan1_recon_bridge",
        "backend": actual_backend,
        "geometry": args.geometry,
        "max_atlases": args.max_atlases,
        "quick": bool(args.quick),
        "gpu_vram_start": query_gpu_vram() if actual_backend == "cuda" else None,
        "status": "running",
    }

    if args.optimize:
        report["optimize"] = True

    def save():
        report["elapsed_s"] = round(time.perf_counter() - t0, 3)
        (job / "bridge_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    try:
        if args.from_npz is not None:
            npz_path = args.from_npz.resolve(strict=True)
            npz_info = inspect_npz(npz_path, video=src)
            report["input_npz"] = npz_info
            report["service"] = {"reused_npz": npz_path.name}
        else:
            assert src is not None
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

        print(f">> Fusing unified geometry ({args.geometry}, backend={actual_backend})...", flush=True)
        report["fusion"] = fuse_from_npz(
            npz_path,
            job,
            video=src,
            geometry_mode=args.geometry,
            grid_res=args.grid,
            max_faces=args.max_faces,
            max_side=args.max_side,
            strict_video_check=args.strict_video_check,
            optimize=args.optimize,
        )
        save()

        print(
            f">> Running multi-atlas texture projection (backend={actual_backend}, max_atlases={args.max_atlases}) & OBJ validation...",
            flush=True,
        )
        t_tex = time.perf_counter()
        cache = job / "sweep" / "dense" / "00_0"
        baked = job / "baked" / "00_0"
        meta = texture_multi_atlas(
            job, cache, baked, max_atlases=args.max_atlases, optimize=args.optimize
        )
        meta["texture_s"] = round(time.perf_counter() - t_tex, 3)
        report["texture"] = meta
        report["model_obj"] = "baked/00_0/Model/roof.obj"
        report["groups"] = 1
        report["status"] = "completed"
        save()

        # Optional Stage 2 & Stage 3 post-processing (failures never downgrade completed base job)
        do_tex = args.postprocess or args.refine_texture or args.native
        do_geom = args.postprocess or args.repair_geometry
        if do_tex or do_geom:
            pp_dir = (
                args.postprocess_dir.resolve()
                if args.postprocess_dir is not None
                else job.with_name(job.name + "_final")
            )
            print(f">> Running integrated Stage 2/3 post-processing -> {pp_dir}", flush=True)
            try:
                pp_summary = run_postprocess(
                    job,
                    pp_dir,
                    refine_texture=do_tex,
                    include_native=args.native,
                    repair_geometry=do_geom,
                    extra_meta={
                        "backend": actual_backend,
                        "input": src.name if src else npz_path.name,
                    },
                )
                report["postprocess"] = {
                    "dir": str(pp_dir),
                    "final_model": str(pp_dir / "Final" / "Model" / "roof.obj"),
                    "report_html": pp_summary.get("report_html"),
                    "texture_choice": pp_summary.get("texture_choice"),
                    "geometry_choice": pp_summary.get("geometry_choice"),
                    "faces": pp_summary.get("faces"),
                    "maps": pp_summary.get("maps"),
                }
            except Exception as pp_exc:
                report["postprocess"] = {
                    "status": "fallback_to_base",
                    "error": repr(pp_exc),
                }
                print(f"[回退] 后处理异常，基础模型仍有效: {pp_exc}", flush=True)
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
