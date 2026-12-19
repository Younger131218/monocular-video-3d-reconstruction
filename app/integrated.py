"""Unified offline 3D reconstruction master orchestrator integrating:
  - Base V3 local CUDA/CPU monocular video reconstruction (app/ & app/sequence/)
  - Gemini Plan 1 neural bridge & multi-atlas 4K OBJ pipeline (app/bridge/)
  - Codex Stage 2 texture seam/native refinement, Stage 3 depth-supported geometry
    hole repair & audit, CPU fallback backend, and offline HTML visual report (texture_lab/)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("PIP_NO_INDEX", "1")
os.environ.setdefault("PYTHONNOUSERSITE", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
SEQ_DIR = APP_DIR / "sequence"
BRIDGE_DIR = APP_DIR / "bridge"
for _p in (str(APP_DIR), str(SEQ_DIR), str(BRIDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)


def _clean_path(raw: str) -> str:
    s = str(raw).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def _local_path(raw: str) -> Path:
    text = _clean_path(raw)
    if not text or text.startswith(("\\\\", "//")) or "://" in text:
        raise ValueError("请使用本机磁盘路径（不接受网络路径或 URL）。")
    path = Path(text).expanduser().resolve()
    if str(path).startswith("\\\\"):
        raise ValueError("不接受网络共享路径。")
    return path


def _resolve_npz(raw: str) -> Path:
    path = _local_path(raw)
    if path.is_dir():
        found = [
            p
            for p in [*path.glob("*.npz"), path / "service" / "service_result.npz"]
            if p.is_file()
        ]
        if len(found) != 1:
            raise ValueError("目录中未找到唯一的 LoopMap .npz 文件，请直接指定 .npz 路径。")
        path = found[0]
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise ValueError(f"找不到有效的 .npz 文件: {path}")
    return path


def _fresh_out(prefix: str, explicit: str | None) -> Path:
    if explicit:
        out = _local_path(explicit)
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out = (REPO_ROOT / "jobs" / f"{prefix}_{stamp}").resolve()
    if out.exists():
        raise ValueError(f"输出目录已存在，请指定新目录: {out}")
    return out


def _py_cmd(script: Path, *argv) -> list[str]:
    return [
        sys.executable,
        *(["-I"] if sys.flags.isolated else []),
        "-B",
        "-X",
        "utf8",
        "-u",
        str(script),
        *map(str, argv),
    ]


def _run_step(label: str, cmd: list[str], log_file: Path) -> int:
    print(f"\n=== {label} ===", flush=True)
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {label} ===\n")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            cwd=str(REPO_ROOT),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            txt = line.rstrip()
            print(txt, flush=True)
            fh.write(txt + "\n")
        return proc.wait()


def _cuda_ready() -> bool:
    try:
        from gpu_match import Matcher

        m = Matcher(limit=64)
        m.close()
        return True
    except Exception:
        return False


def cmd_npz(args: argparse.Namespace) -> int:
    """Mode B: Direct LoopMap .npz (+ optional original video) -> full integrated Stages 1-4."""
    if args.interactive and not args.demo:
        print("=== 整合离线重建 · 导入 LoopMap NPZ 全流程 ===", flush=True)
        print("不启动 LoopMap 服务、不上传网络，支持将文件拖入窗口。", flush=True)
        if not args.npz:
            args.npz = input("1. LoopMap 导出的 .npz 路径（必填）: ").strip()
        if not args.video:
            args.video = input("2. 对应的原始视频路径（可选，无原视频直接回车）: ").strip() or None
        choice = input(
            "3. 回车=标准整合全流程(融合+贴图优化+补面) | 1=快速整合 | 2=仅基础融合 | 3=额外对比原片高清重排(native)\n> "
        ).strip()
        if choice not in ("", "1", "2", "3"):
            raise ValueError("选项无效，请输入 回车 / 1 / 2 / 3。")
        args.quick = args.quick or (choice == "1")
        args.base_only = args.base_only or (choice == "2")
        args.native = args.native or (choice == "3")

    out_root = _fresh_out("integrated_npz" if not args.demo else "integrated_demo", args.out)
    out_root.mkdir(parents=True, exist_ok=False)
    log_file = out_root / "run.log"
    t0 = time.perf_counter()

    if args.demo:
        from demo_sample import generate

        npz_path = out_root / "demo.npz"
        generate(npz_path)
        video_path = None
        args.quick = True
        print(f"[演示样例] 已离线生成 36 帧合成测试数据: {npz_path}", flush=True)
    else:
        if not args.npz:
            raise ValueError("请指定 LoopMap .npz 文件路径，或使用 --demo 运行离线合成验证。")
        npz_path = _resolve_npz(args.npz)
        video_path = _local_path(args.video) if args.video else None
        if video_path is not None and not video_path.is_file():
            raise ValueError(f"找不到视频文件: {video_path}")

    if shutil.disk_usage(out_root).free < 1024**3:
        raise OSError("当前磁盘剩余空间不足 1 GB，请更换空间充足的磁盘路径。")

    base_dir = out_root / "base"
    bridge_argv = [
        str(base_dir),
        "--from-npz",
        str(npz_path),
        "--backend",
        args.backend,
        "--geometry",
        args.geometry,
    ]
    if video_path is not None:
        bridge_argv.extend(["--video-file", str(video_path), "--strict-video-check"])
    if args.quick:
        bridge_argv.append("--quick")
    if args.optimize:
        bridge_argv.append("--optimize")

    code = _run_step(
        "阶段 1 · 全局深度融合与多图集基础出模 (Gemini Bridge + CUDA/CPU 后端)",
        _py_cmd(BRIDGE_DIR / "run_bridge.py", *bridge_argv),
        log_file,
    )
    if code != 0:
        print(f"[失败] 阶段 1 基础重建失败（退出码 {code}），日志见 {log_file}", flush=True)
        return code

    base_report = json.loads((base_dir / "bridge_report.json").read_text(encoding="utf-8"))
    from postprocess import run_postprocess

    summary = run_postprocess(
        base_dir,
        out_root,
        refine_texture=not args.base_only,
        include_native=bool(args.native and not args.base_only),
        repair_geometry=not (args.base_only or args.no_repair),
        extra_meta={
            "mode": "demo" if args.demo else "npz",
            "input": npz_path.name,
            "video": video_path.name if video_path else None,
            "backend": base_report.get("backend", args.backend),
            "base_report": "base/bridge_report.json",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from postprocess import render_html_report

    render_html_report(out_root, summary)
    print(f"\n[全部完成] 总耗时 {summary['elapsed_s']} 秒", flush=True)
    print(f"  最终模型: {out_root / 'Final' / 'Model' / 'roof.obj'}", flush=True)
    print(f"  视觉报告: {out_root / 'report.html'}", flush=True)
    return 0


def cmd_service(args: argparse.Namespace) -> int:
    """Mode A: Offline/LAN LoopMap service + video -> auto-tune -> full integrated Stages 1-4."""
    from autotune import auto_tune_params, inspect_video
    from client import DEFAULT_ENDPOINT
    from launcher import (
        check_connectivity,
        load_saved_endpoint,
        normalize_endpoint,
        prompt_endpoint,
        prompt_video,
    )

    video = _local_path(args.video) if args.video else None
    if args.non_interactive:
        endpoint = normalize_endpoint(args.endpoint or load_saved_endpoint()) or DEFAULT_ENDPOINT
        check_res = check_connectivity(endpoint)
        if check_res is None:
            return 2
        if video is None or not video.is_file():
            raise ValueError("--non-interactive 模式必须提供有效视频路径。")
    else:
        endpoint, check_res = prompt_endpoint(args.endpoint)
        video = prompt_video(video)

    out_root = _fresh_out("integrated_service", args.out)
    out_root.mkdir(parents=True, exist_ok=False)
    log_file = out_root / "run.log"
    t0 = time.perf_counter()

    info = inspect_video(video)
    tuned = auto_tune_params(info, check_res["gpu_vram"], endpoint)
    print(
        f"\n[自动调参] {info['name']} ({info['width']}x{info['height']}, {info['duration_s']}s) -> "
        f"mode={tuned['service_mode']}, geometry={tuned['geometry']}, fps={tuned['fps']}, "
        f"grid={tuned['grid']}, max_faces={tuned['max_faces']}, max_atlases={tuned['max_atlases']}, low_vram={tuned['low_vram']}",
        flush=True,
    )

    base_dir = out_root / "base"
    bridge_argv = [
        str(video),
        str(base_dir),
        "--endpoint",
        endpoint,
        "--backend",
        args.backend,
        "--service-mode",
        tuned["service_mode"],
        "--geometry",
        tuned["geometry"],
        "--fps",
        str(tuned["fps"]),
        "--max-steps",
        str(tuned["max_steps"]),
        "--accelerate",
        tuned["accelerate"],
        "--grid",
        str(tuned["grid"]),
        "--max-faces",
        str(tuned["max_faces"]),
        "--max-atlases",
        str(tuned["max_atlases"]),
    ]
    if tuned["low_vram"]:
        bridge_argv.append("--low-vram")
    if args.optimize:
        bridge_argv.append("--optimize")
    if tuned.get("pre_sample"):
        bridge_argv.extend(["--pre-sample", "--max-frames", str(tuned.get("max_frames", 180))])

    code = _run_step(
        "阶段 1 · LoopMap 全局解算 + 融合与多图集基础出模",
        _py_cmd(BRIDGE_DIR / "run_bridge.py", *bridge_argv),
        log_file,
    )
    if code != 0:
        print(f"[失败] 阶段 1 失败（退出码 {code}），日志见 {log_file}", flush=True)
        return code

    base_report = json.loads((base_dir / "bridge_report.json").read_text(encoding="utf-8"))
    base_report["auto_tune"] = {"video": info, "params": tuned}
    (base_dir / "bridge_report.json").write_text(
        json.dumps(base_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    from postprocess import render_html_report, run_postprocess

    summary = run_postprocess(
        base_dir,
        out_root,
        refine_texture=not args.base_only,
        include_native=bool(args.native and not args.base_only),
        repair_geometry=not (args.base_only or args.no_repair),
        extra_meta={
            "mode": "service",
            "endpoint": endpoint,
            "input": video.name,
            "backend": base_report.get("backend", args.backend),
            "base_report": "base/bridge_report.json",
        },
    )
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    render_html_report(out_root, summary)
    print(f"\n[全部完成] 总耗时 {summary['elapsed_s']} 秒", flush=True)
    print(f"  最终模型: {out_root / 'Final' / 'Model' / 'roof.obj'}", flush=True)
    print(f"  视觉报告: {out_root / 'report.html'}", flush=True)
    return 0


def cmd_local(args: argparse.Namespace) -> int:
    """Mode C: Pure local video (zero LoopMap service, zero NPZ) -> V3 CUDA or CPU general fallback."""
    if not args.video:
        raw = input("请输入或拖入本地视频文件路径: ").strip()
        if not raw:
            raise ValueError("未提供视频路径。")
        args.video = raw
    video = _local_path(args.video)
    if not video.is_file():
        raise ValueError(f"找不到视频文件: {video}")

    use_gpu = args.backend == "cuda" or (args.backend == "auto" and _cuda_ready())
    if args.backend == "cuda" and not _cuda_ready():
        raise RuntimeError("已指定 --backend cuda，但当前机器未检测到可用的 NVIDIA CUDA 驱动/GPU。")

    prefix = "local_v3_fast" if (use_gpu and args.fast) else ("local_v3_gpu" if use_gpu else "local_cpu")
    out_dir = _fresh_out(prefix, args.out)
    if use_gpu:
        argv = [str(video), str(out_dir), "--align"]
        if args.fast:
            argv.append("--fast")
        cmd = _py_cmd(SEQ_DIR / "automatic.py", *argv)
        print(f"[本地模式] 使用 V3 CUDA 自动分段重建 -> {out_dir}", flush=True)
        code = subprocess.run(cmd, cwd=str(REPO_ROOT)).returncode
        print(f"\n输出目录: {out_dir}", flush=True)
        print(f"分段模型: {out_dir / 'baked'}\\*\\Model\\roof.obj", flush=True)
        print(f"对齐组合: {out_dir / 'aligned'}\\group_*\\scene.obj", flush=True)
        return code

    cmd = _py_cmd(APP_DIR / "run.py", "video", str(video), "--out", str(out_dir))
    print(f"[本地模式] 未检测到可用 CUDA GPU（或已选 CPU），使用 CPU 通用重建 -> {out_dir}", flush=True)
    code = subprocess.run(cmd, cwd=str(REPO_ROOT)).returncode
    print(f"\n输出目录: {out_dir}", flush=True)
    print(f"最终模型: {out_dir / 'model' / 'roof.obj'}", flush=True)
    return code


def cmd_refine(args: argparse.Namespace) -> int:
    """Mode D: Run Codex Stage 2/3 texture refinement & geometry repair on an existing bridge job."""
    job_dir = _local_path(args.job)
    out_root = _fresh_out("refined", args.out)
    from postprocess import run_postprocess

    summary = run_postprocess(
        job_dir,
        out_root,
        refine_texture=not args.no_texture,
        include_native=bool(args.native and not args.no_texture),
        repair_geometry=not args.no_repair,
        extra_meta={"mode": "refine", "input": job_dir.name},
    )
    print(f"\n[优化完成] 最终模型: {out_root / 'Final' / 'Model' / 'roof.obj'}", flush=True)
    print(f"  视觉报告: {summary['report_html']}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_npz = sub.add_parser("npz", help="导入 LoopMap .npz (+可选原视频) 运行完整整合管线 (阶段1-4)")
    p_npz.add_argument("npz", nargs="?", default=None, help="LoopMap 导出的 .npz 路径")
    p_npz.add_argument("--video", default=None, help="可选对应的原始视频路径")
    p_npz.add_argument("--out", default=None, help="新输出目录（默认自动创建 jobs/integrated_npz_*）")
    p_npz.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    p_npz.add_argument("--geometry", choices=("neural", "plane", "hybrid"), default="neural")
    p_npz.add_argument("--quick", action="store_true")
    p_npz.add_argument("--optimize", action="store_true", help="启用尺度归一、薄结构保护和遮挡感知贴图")
    p_npz.add_argument("--native", action="store_true", help="额外对比原片分辨率图集重排")
    p_npz.add_argument("--base-only", action="store_true", help="仅做阶段 1 基础重建")
    p_npz.add_argument("--no-repair", action="store_true", help="跳过阶段 3 几何补面")
    p_npz.add_argument("--demo", action="store_true", help="离线生成 36 帧合成样例并跑通完整 4 阶段验证")
    p_npz.add_argument("--interactive", action="store_true", help="交互式引导输入")
    p_npz.set_defaults(func=cmd_npz)

    p_svc = sub.add_parser("service", help="联动离线/内网 LoopMap 服务，自动调参并运行完整整合管线 (阶段1-4)")
    p_svc.add_argument("video", nargs="?", default=None, help="输入视频路径")
    p_svc.add_argument("--endpoint", default=None, help="LoopMap 服务地址 (默认 http://127.0.0.1:7860)")
    p_svc.add_argument("--out", default=None, help="新输出目录")
    p_svc.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    p_svc.add_argument("--optimize", action="store_true", help="启用尺度归一、薄结构保护和遮挡感知贴图")
    p_svc.add_argument("--native", action="store_true", help="额外对比原片分辨率图集重排")
    p_svc.add_argument("--base-only", action="store_true", help="仅做阶段 1 基础重建")
    p_svc.add_argument("--no-repair", action="store_true", help="跳过阶段 3 几何补面")
    p_svc.add_argument("--non-interactive", action="store_true")
    p_svc.set_defaults(func=cmd_service)

    p_loc = sub.add_parser("local", help="纯本地视频直出（无需 LoopMap 服务，自动选 V3 CUDA 或 CPU 兜底）")
    p_loc.add_argument("video", nargs="?", default=None, help="输入视频路径")
    p_loc.add_argument("--out", default=None, help="新输出目录")
    p_loc.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    p_loc.add_argument("--fast", action="store_true", help="V3 GPU 快速模式")
    p_loc.set_defaults(func=cmd_local)

    p_ref = sub.add_parser("refine", help="对已有基础任务目录单独运行阶段 2 贴图优化与阶段 3 几何补面")
    p_ref.add_argument("job", help="已完成的基础任务目录（含 images/、sweep/dense/00_0/、baked/00_0/Model/）")
    p_ref.add_argument("--out", default=None, help="新输出目录（必须在原任务目录之外）")
    p_ref.add_argument("--native", action="store_true", help="额外对比原片分辨率图集重排")
    p_ref.add_argument("--no-texture", action="store_true", help="跳过阶段 2 贴图优化")
    p_ref.add_argument("--no-repair", action="store_true", help="跳过阶段 3 几何补面")
    p_ref.set_defaults(func=cmd_refine)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[已中断] 用户取消操作。", flush=True)
        sys.exit(130)
    except Exception as exc:
        print(f"\n[错误] {exc}", flush=True)
        sys.exit(1)
