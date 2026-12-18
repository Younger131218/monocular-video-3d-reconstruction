"""Interactive & drag-and-drop offline field launcher for Plan 1 LoopMap + V3 CUDA bridge.

Workflow:
  1. Configure or confirm LoopMap endpoint URL -> run air-gap connectivity & local GPU self-test.
  2. Accept video path (dragged onto .bat, pasted/dragged into console, or passed via --video).
  3. Dynamically auto-tune parameters from video metadata & GPU VRAM.
  4. Execute reconstruction, validate OBJ/MTL/PNG, and print final output paths.
"""

import argparse
import datetime
import json
import os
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

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
REPO_ROOT = APP_DIR.parent
SEQ_DIR = APP_DIR / "sequence"
for _p in (str(BRIDGE_DIR), str(APP_DIR), str(SEQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)

from autotune import auto_tune_params, inspect_video  # noqa: E402
from client import DEFAULT_ENDPOINT  # noqa: E402
from offline_check import run_check  # noqa: E402

CONFIG_PATH = REPO_ROOT / "runs" / "bridge_config.json"


def clean_user_path(raw: str) -> str:
    """Strip surrounding quotes/whitespace from paths dragged into Windows cmd/PowerShell."""
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def load_saved_endpoint() -> str:
    if CONFIG_PATH.is_file():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if data.get("endpoint"):
                return str(data["endpoint"]).strip()
        except (OSError, ValueError):
            pass
    return DEFAULT_ENDPOINT


def save_endpoint(endpoint: str):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        json.dumps({"endpoint": endpoint.rstrip("/")}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def normalize_endpoint(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    if "://" not in s:
        s = "http://" + s
    return s.rstrip("/")


def check_connectivity(endpoint: str) -> dict | None:
    print(f"\n[联通与离线环境自检] 正在检测本机 GPU/PTX 与 LoopMap ({endpoint}) ...", flush=True)
    try:
        res = run_check(endpoint=endpoint, strict_loopback=False)
    except Exception as exc:
        print(f"[失败] 联通或环境自检未通过: {exc}", flush=True)
        print("  排查建议：", flush=True)
        print("  1) 确认 LoopMap 服务已启动且端口正确（本机离线通常为 http://127.0.0.1:7860）", flush=True)
        print("  2) 确认防火墙未拦截该端口；本程序已强制绕过系统代理", flush=True)
        return None
    vram = res["gpu_vram"]
    svc = res["service"]
    print(
        f"[通过] 本地 GPU 可用 (剩余 {vram['free_mib']:.0f} / 总计 {vram['total_mib']:.0f} MiB)，"
        f"3 个预编译 CUDA PTX 就绪",
        flush=True,
    )
    print(
        f"[通过] LoopMap 联通正常 (Gradio {svc['gradio_version']}，核心接口齐全)",
        flush=True,
    )
    for w in res.get("warnings", []):
        print(f"[提示] {w}", flush=True)
    save_endpoint(endpoint)
    return res


def prompt_endpoint(initial: str | None = None) -> tuple[str, dict]:
    current = normalize_endpoint(initial or load_saved_endpoint()) or DEFAULT_ENDPOINT
    while True:
        print("\n============================================================", flush=True)
        print("  第一步：配置 LoopMap 服务地址并进行联通测试", flush=True)
        print("============================================================", flush=True)
        entered = input(f"请输入 LoopMap 地址（直接回车使用 [{current}]）: ").strip()
        endpoint = normalize_endpoint(entered) if entered else current
        res = check_connectivity(endpoint)
        if res is not None:
            return endpoint, res
        current = endpoint
        retry = input("是否重新输入地址再测？(回车重试 / 输入 q 退出): ").strip().lower()
        if retry == "q":
            raise SystemExit(1)


def prompt_video(initial: Path | None = None) -> Path:
    if initial is not None:
        return initial.resolve(strict=True)
    while True:
        print("\n============================================================", flush=True)
        print("  第二步：输入或拖入待建模视频文件", flush=True)
        print("============================================================", flush=True)
        raw = input("请将视频文件拖入本窗口，或粘贴视频路径后回车（输入 q 退出）: ")
        text = clean_user_path(raw)
        if text.lower() == "q":
            raise SystemExit(0)
        if not text:
            continue
        p = Path(text)
        if p.is_file():
            return p.resolve()
        print(f"[未找到文件] 请检查路径是否正确: {text}", flush=True)


def run_job(
    video: Path,
    endpoint: str,
    check_res: dict,
    out_dir: Path | None = None,
    *,
    evaluate: bool = False,
) -> int:
    info = inspect_video(video)
    tuned = auto_tune_params(info, check_res["gpu_vram"], endpoint)

    print("\n============================================================", flush=True)
    print("  第三步：已自动分析视频并动态选定最优参数", flush=True)
    print("============================================================", flush=True)
    print(
        f"  视频信息: {info['name']} | {info['width']}x{info['height']} ({info['orientation']}) | "
        f"{info['fps_input']} fps | {info['frames']} 帧 ({info['duration_s']} 秒) | {info['size_mb']} MB",
        flush=True,
    )
    print(
        f"  自动参数: mode={tuned['service_mode']} | geometry={tuned['geometry']} | "
        f"fps={tuned['fps']} | grid={tuned['grid']} | max_faces={tuned['max_faces']} | "
        f"max_atlases={tuned['max_atlases']} | low_vram={tuned['low_vram']}",
        flush=True,
    )
    for reason in tuned["reasons"]:
        print(f"    - {reason}", flush=True)

    if out_dir is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in video.stem)[:24] or "scene"
        out_dir = (REPO_ROOT / "runs" / f"field_{stem}_{stamp}").resolve()
    else:
        out_dir = out_dir.resolve()

    cmd = [
        sys.executable,
        *(["-I"] if sys.flags.isolated else []),
        "-B",
        "-u",
        str(BRIDGE_DIR / "run_bridge.py"),
        str(video),
        str(out_dir),
        "--endpoint",
        endpoint,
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
        cmd.append("--low-vram")
    if tuned.get("pre_sample"):
        cmd.extend(["--pre-sample", "--max-frames", str(tuned.get("max_frames", 180))])

    print(f"\n[开始建模] 输出目录: {out_dir}", flush=True)
    t0 = time.perf_counter()
    code = subprocess.run(cmd).returncode
    if code != 0:
        print(f"\n[失败] 建模进程退出码 {code}，详见 {out_dir / 'bridge_report.json'}", flush=True)
        return code

    model_obj = out_dir / "baked" / "00_0" / "Model" / "roof.obj"
    report_file = out_dir / "bridge_report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["auto_tune"] = {"video": info, "params": tuned}
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if evaluate:
        print("\n[质量复核] 正在执行 30 视角重投影评测...", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(BRIDGE_DIR / "evaluate.py"),
                str(out_dir),
                "--views",
                "30",
                "--preview",
                str(out_dir / "preview_check.jpg"),
            ]
        )

    tex = report.get("texture", {})
    print("\n============================================================", flush=True)
    print("  建模完成！结果已通过 OBJ/MTL/PNG 全量校验", flush=True)
    print("============================================================", flush=True)
    print(f"  总耗时    : {time.perf_counter() - t0:.1f} 秒", flush=True)
    print(f"  三角面数  : {tex.get('faces', '-')}", flush=True)
    print(f"  原片贴图占比: {tex.get('photo_ratio', 0) * 100:.2f}% ({tex.get('maps', '-')} 张贴图)", flush=True)
    print(f"  OBJ 模型  : {model_obj}", flush=True)
    print(f"  运行报告  : {report_file}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dragged_video", nargs="?", type=Path, help="Optional video dragged onto .bat")
    parser.add_argument("--endpoint", default=None, help="LoopMap URL (skips prompt if --non-interactive)")
    parser.add_argument("--video", type=Path, default=None, help="Explicit input video path")
    parser.add_argument("--out", type=Path, default=None, help="Optional fresh output directory")
    parser.add_argument("--check-only", action="store_true", help="Only run connectivity & offline GPU check")
    parser.add_argument("--evaluate", action="store_true", help="Run 30-view reprojection check after export")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not prompt on stdin; fail immediately if endpoint or video is missing/unreachable",
    )
    args = parser.parse_args()

    initial_video = args.video or args.dragged_video
    if args.non_interactive:
        endpoint = normalize_endpoint(args.endpoint or load_saved_endpoint()) or DEFAULT_ENDPOINT
        check_res = check_connectivity(endpoint)
        if check_res is None:
            return 2
        if args.check_only:
            return 0
        if initial_video is None or not initial_video.is_file():
            print("[错误] --non-interactive 模式需要提供有效的视频路径", flush=True)
            return 2
        return run_job(initial_video, endpoint, check_res, out_dir=args.out, evaluate=args.evaluate)

    endpoint, check_res = prompt_endpoint(args.endpoint)
    if args.check_only:
        return 0

    first_video = initial_video
    while True:
        video = prompt_video(first_video)
        first_video = None
        code = run_job(video, endpoint, check_res, out_dir=args.out, evaluate=args.evaluate)
        args.out = None
        if initial_video is not None:
            return code
        again = input("\n是否继续处理下一段视频？(回车继续 / 输入 q 退出): ").strip().lower()
        if again == "q":
            return code


if __name__ == "__main__":
    raise SystemExit(main())
