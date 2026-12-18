"""One denser local pass over missing blocks. Never modifies the first pass."""

import argparse
import json
import time
from pathlib import Path

start = time.perf_counter()
from run_sequence import execute


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("first_pass", type=Path)
    parser.add_argument("retry_job", type=Path)
    parser.add_argument(
        "--include-weak",
        action="store_true",
        help="Also sample parts flagged in parts.csv for too few consistent depth frames.",
    )
    args = parser.parse_args()
    src = args.video.resolve(strict=True)
    job = args.first_pass.resolve(strict=True)
    dest = args.retry_job.resolve()
    report = read(job / "timing.json")
    if not __debug__ or report["status"] not in {"partial", "completed", "no_output"}:
        parser.error("Run without -O, on a finished job.")
    if src.stat().st_size != report["file_bytes"]:
        parser.error("Input size differs from the original video.")
    dest.mkdir(parents=True, exist_ok=False)
    index = read(job / "index.json")
    frames = [int(index[k].removeprefix("frame_")) for k in sorted(index)]
    pad = round(1.5 * report["input"]["fps_input"])
    total = report["input"]["frames_read"]
    ledger = {}
    for block, (a, b) in enumerate(report["ranges"]):
        if any(
            int(key.split("_")[0]) == block
            and "failed" not in item
            and (
                not args.include_weak
                or (item["depth"] >= 10 and item["depth"] >= 0.6 * (b - a))
            )
            for key, item in report["segments"].items()
        ):
            continue
        lo = (frames[a - 1] + frames[a] + 1) // 2 if a else 0
        hi = (frames[b - 1] + frames[b] + 1) // 2 if b < len(frames) else total
        window = (max(0, lo - pad), min(total, hi + pad))
        name = f"part_{block + 1:02d}"
        folder = dest / name
        item = ledger[name] = {
            "target_half_open": [lo, hi],
            "window_half_open": window,
            "components": {},
        }
        print("Retry", name, window, flush=True)
        try:
            execute(src, folder, time.perf_counter(), frame_window=window, fps=10.0)
            second = read(folder / "timing.json")
            keys = read(folder / "index.json")
            for key, data in second["segments"].items():
                if "failed" in data:
                    continue
                good = [
                    int(keys[s].removeprefix("frame_")) for s in data["valid_keyframes"]
                ]
                item["components"][key] = [i for i in good if lo <= i < hi]
        except (ValueError, RuntimeError, OSError) as exc:
            item["error"] = repr(exc)
        item["has_target_depth"] = any(len(v) >= 3 for v in item["components"].values())
    result = {"retry": ledger, "elapsed_s": round(time.perf_counter() - start, 3)}
    (dest / "retry.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result, flush=True)
    return 0 if all(i["has_target_depth"] for i in ledger.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
