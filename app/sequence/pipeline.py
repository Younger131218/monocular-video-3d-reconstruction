"""Process independent sections in separate processes, avoiding global chdir races."""

import concurrent.futures as cf
import time

import photoobj
import plane


def compute_part(job, key):
    started = time.perf_counter()
    stats = plane.run(job, job / "blocks", job / "sweep/dense", [key])
    for component, data in stats.items():
        if "failed" in data:
            continue
        tick = time.perf_counter()
        try:
            data.update(
                photoobj.texture(
                    job, job / "sweep/dense" / component, job / "baked" / component
                )
            )
            data["texture_s"] = time.perf_counter() - tick
        except (RuntimeError, ValueError, AssertionError) as exc:
            data["failed"] = repr(exc)
        print(
            "export",
            component,
            data.get("photos"),
            data.get("failed", "OK"),
            round(time.perf_counter() - started, 2),
            flush=True,
        )
    return stats


def build(job, blocks):
    items = sorted(enumerate(blocks), key=lambda kv: kv[1][0] - kv[1][1])
    result = {}
    if len(items) < 2:
        if items:
            result = compute_part(job, "00")
    else:
        with cf.ProcessPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(compute_part, job, f"{i:02d}") for i, _ in items]
            for task in cf.as_completed(tasks):
                result.update(task.result())
    return dict(sorted(result.items()))
