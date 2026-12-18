"""Run the local reconstruction and a single denser pass on failed blocks."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument(
        "--align",
        action="store_true",
        help="Additionally export assemblies passing track and camera checks",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use parallel OpenCV RootSIFT for primary and adaptive frames",
    )
    args = parser.parse_args()
    src = args.video.resolve(strict=True)
    job = args.job.resolve()
    if job.exists() or not src.is_file():
        parser.error("Provide a video file and a fresh job directory")
    started = time.perf_counter()

    def run(name, *paths):
        script = Path(__file__).with_name(name)
        return subprocess.run(
            [sys.executable, "-B", "-u", str(script), str(src), *map(str, paths)]
        ).returncode

    code = run("run_sequence.py", job, *(["--fast"] if args.fast else []))
    if code not in (0, 2, 3) or not (job / "timing.json").is_file():
        return code or 1
    report = json.loads((job / "timing.json").read_text(encoding="utf8"))
    result = {
        "main_wall_s": round(time.perf_counter() - started, 3),
        "first_pass": report["status"],
        "missing_blocks": report["missing_blocks"],
    }
    if report["missing_blocks"]:
        retry = time.perf_counter()
        subcode = run("retry_sequence.py", job, job / "retry")
        result["retry_wall_s"] = round(time.perf_counter() - retry, 3)
        result["retry_exit"] = subcode
    if args.align and code in (0, 2):
        before = time.perf_counter()
        result["alignment_exit"] = subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                str(Path(__file__).with_name("align.py")),
                str(job),
                str(job / "aligned"),
            ]
        ).returncode
        result["alignment_wall_s"] = round(time.perf_counter() - before, 3)
        if result["alignment_exit"] and not code:
            code = 4
    result["wall_s"] = round(time.perf_counter() - started, 3)
    (job / "wall.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result, flush=True)
    # Even a successful retry needs human review and remains a separate model.
    return code


if __name__ == "__main__":
    sys.exit(main())
