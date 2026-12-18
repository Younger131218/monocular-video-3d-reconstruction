"""Re-export textured OBJs from a completed job's dense caches, without rerunning SfM."""

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path


def export_cached(source, dest, key):
    start = time.perf_counter()
    from photoobj import texture

    cache = source / "sweep" / "dense" / key
    try:
        item = texture(source, cache, dest / "baked" / key, save_stats=False)
    except (OSError, ValueError, RuntimeError, AssertionError, KeyError) as error:
        item = {"failed": repr(error)}
    item["elapsed_s"] = round(time.perf_counter() - start, 3)
    print(key, item, flush=True)
    return key, item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "job", type=Path, help="Original job containing images and sweep/dense"
    )
    parser.add_argument(
        "dest", type=Path, help="New output folder outside the source job"
    )
    parser.add_argument(
        "--only", nargs="+", help="Process selected cache keys, e.g. 04_0 08_0"
    )
    parser.add_argument("--workers", choices=(1, 2), type=int, default=2)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep OBJ validation enabled")
    source = args.job.resolve(strict=True)
    dest = args.dest.resolve()
    if dest.exists() or dest.is_relative_to(source):
        parser.error("Use a new output folder outside the source job")
    started = time.perf_counter()
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    os.environ.update(
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    log = source / "timing.json"
    if not log.is_file() or not (source / "images").is_dir():
        parser.error("Missing timing.json or images. Use the original job folder.")
    segments = json.loads(log.read_text(encoding="utf-8"))["segments"]
    keys = {k for k, v in segments.items() if "failed" not in v and v.get("faces", 0)}
    if args.only:
        missing = set(args.only) - keys
        if missing:
            parser.error("Unknown or failed components: " + ", ".join(sorted(missing)))
        keys = set(args.only)
    if not keys:
        parser.error("No completed components in source job")
    for key in sorted(keys):
        if len(key.split("_")) != 2 or not all(k.isdecimal() for k in key.split("_")):
            parser.error(f"Invalid key {key!r}")
        cached = source / "sweep" / "dense" / key
        for name in ("mesh.npz", "poses.json", "depth.npy"):
            if not (cached / name).is_file():
                parser.error(f"Missing {key}/{name}")
    work = sorted(keys, key=lambda k: (-segments[k].get("depth", 0), k))
    dest.mkdir(parents=True, exist_ok=False)
    workers = min(len(work), args.workers)
    if workers == 1:
        output = dict(export_cached(source, dest, key) for key in work)
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(export_cached, source, dest, key) for key in work]
            output = dict(task.result() for task in cf.as_completed(tasks))
    failed = sorted(key for key, item in output.items() if "failed" in item)
    report = dict(
        workers=workers,
        elapsed_s=round(time.perf_counter() - started, 3),
        failed=failed,
        segments=dict(sorted(output.items())),
    )
    (dest / "refresh.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Finished {len(keys) - len(failed)} of {len(keys)} in {report['elapsed_s']} s"
    )
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
