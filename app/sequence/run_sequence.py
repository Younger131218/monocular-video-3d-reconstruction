"""One unattended run from a local video. See the timing ledger in the job folder."""

import sys
import time

t0 = time.perf_counter()
import json
import os

for key, value in [
    ("OMP_NUM_THREADS", "4"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
]:
    os.environ[key] = value
import argparse
import csv
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import frontend
import pipeline
import resample
import segments


def write_index(job, report, index):
    """List input spans and evidence for each independent model, including errors."""
    names = sorted(index)
    fps = report["input"]["fps_input"]
    with (job / "parts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(
            [
                "区段",
                "首帧秒数",
                "末帧秒数",
                "抽帧",
                "有效深度帧",
                "融合帧",
                "三角面",
                "原片投影面",
                "融合色面",
                "相对路径",
                "处理说明",
            ]
        )
        for block, (start, stop) in enumerate(report["ranges"]):
            first, last = [
                round(int(index[names[i]].removeprefix("frame_")) / fps, 3)
                for i in (start, stop - 1)
            ]
            parts = [
                (key, data)
                for key, data in report["segments"].items()
                if int(key.split("_")[0]) == block
            ]
            if not parts:
                parts = [(f"{block:02d}", {"failed": "缺少可用的相机位置"})]
            for key, data in parts:
                path = ""
                note = "重建失败，详见 timing.json"
                if "failed" not in data:
                    path = f"baked/{key}/Model/roof.obj"
                    note = "局部坐标"
                    if data["depth"] < 10 or data["depth"] < 0.6 * (stop - start):
                        note = "深度帧偏少，需复核"
                rows.writerow(
                    [
                        key,
                        first,
                        last,
                        stop - start,
                        *(
                            data.get(k, 0)
                            for k in (
                                "depth",
                                "integrated",
                                "faces",
                                "photos",
                                "fallback",
                            )
                        ),
                        path,
                        note,
                    ]
                )


def main():
    cli = argparse.ArgumentParser(
        description="Local CUDA video reconstruction. Creates a new job folder with one OBJ per component."
    )
    cli.add_argument("video", type=Path)
    cli.add_argument("job", type=Path)
    cli.add_argument("--fast", action="store_true", help="Extract RootSIFT with OpenCV")
    args = cli.parse_args()
    src = args.video.resolve(strict=True)
    job = args.job.resolve()
    if not src.is_file():
        cli.error("Input must be a video file")
    if job.exists():
        cli.error("Use a new output directory to avoid overwriting a previous run")
    if not __debug__:
        cli.error("Run without -O so OBJ checks remain enabled")
    return execute(src, job, t0, fast=args.fast)


def execute(src, job, t0, frame_window=None, fps=3.33, fast=False):
    job.mkdir(parents=True, exist_ok=False)
    report = {"steps": {}, "status": "running", "file_bytes": src.stat().st_size}
    last = t0

    def save():
        report["elapsed_s"] = round(time.perf_counter() - t0, 3)
        (job / "timing.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def mark(k):
        nonlocal last
        now = time.perf_counter()
        report["steps"][k] = round(now - last, 3)
        print("STEP", k, report["steps"][k], "elapsed", round(now - t0, 3), flush=True)
        last = now
        save()

    try:
        mark("init")
        report["input"] = frontend.compute(
            src, job, mark, fps=fps, frame_window=frame_window, fast=fast
        )
        if frame_window is None:
            blocks = resample.refine(src, job, mark, report["input"])
        else:
            blocks = segments.breaks(*segments.support(job))
        report["ranges"] = blocks
        print("Blocks", blocks, flush=True)
        segments.solve(job, job / "blocks", blocks)
        mark("poses")
        report["segments"] = pipeline.build(job, blocks)
        mark("depth_texture_verify")
        index = json.loads((job / "index.json").read_text())
        seen = set()
        fused = set()
        for key, info in report["segments"].items():
            if "failed" in info:
                continue
            folder = job / "sweep/dense" / key
            if not (folder / "export.json").exists():
                info["failed"] = "OBJ export failed, check export_error.txt"
                continue
            info.update(json.loads((folder / "export.json").read_text()))
            poses = json.loads((folder / "poses.json").read_text())
            seen.update(p["name"] for p in poses)
            ids = np.load(folder / "mesh.npz")["good"]
            used = [poses[j]["name"] for j in ids]
            fused.update(used)
            info["valid_keyframes"] = used
        report["usable_poses"] = len(seen)
        report["depth_supported"] = len(fused)
        report["gaps"] = sorted(set(index) - fused)
        report["missing_blocks"] = [
            i
            for i in range(len(blocks))
            if not any(
                int(k.split("_")[0]) == i and "failed" not in v
                for k, v in report["segments"].items()
            )
        ]
        report["status"] = "completed"
        if report["missing_blocks"] or any(
            "failed" in v for v in report["segments"].values()
        ):
            report["status"] = "partial"
        if not fused:
            report["status"] = "no_output"
        write_index(job, report, index)
    except BaseException as err:
        report["error"] = repr(err)
        report["status"] = "failed"
        raise
    finally:
        save()
        print(report["status"], report["elapsed_s"], flush=True)
    return {"completed": 0, "partial": 2, "no_output": 3}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
