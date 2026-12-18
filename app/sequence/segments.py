import concurrent.futures as cf
import json
import shutil
import sqlite3
import time

import numpy as np
import pycolmap as pc


def support(folder):
    with sqlite3.connect(
        "file:" + (folder / "colmap.db").resolve().as_posix() + "?mode=ro", uri=True
    ) as db:
        pics = sorted(db.execute("select name,image_id from images"))
        ids = {k: i for i, (_, k) in enumerate(pics)}
        M = np.zeros((len(ids), len(ids)), np.int32)
        for key, n in db.execute(
            "select pair_id,rows from two_view_geometries where rows>=20"
        ):
            i = ids[key // 2147483647]
            j = ids[key % 2147483647]
            M[i, j] = M[j, i] = n
    N = len(ids)
    if N < 5:
        raise ValueError("Need five or more selected frames")
    rank = np.array(
        [
            np.sort(M[max(i - 9, 0) : i, i : i + 9].flatten())[-3:][::-1]
            for i in range(1, N)
        ]
    )
    return M, rank


def breaks(M, rank):
    score = (
        np.minimum(rank[:, 0], 100)
        + np.minimum(rank[:, 1], 90)
        + np.minimum(rank[:, 2], 60)
    )
    weak = [
        i + 1
        for i, (best, second, third) in enumerate(rank)
        if best < 48 or second < 27 or (third < 36 and second > 90)
    ]
    splits = [0]
    for i in weak:
        if i - splits[-1] < 7 and i != 1 and splits[-1] > 0:
            if score[i - 1] < score[splits[-1] - 1]:
                splits[-1] = i
        else:
            splits.append(i)
    splits.append(len(M))
    blocks = []
    for i, j in zip(splits, splits[1:]):
        if j - i < 5:
            continue
        ranges = [i]
        while j - ranges[-1] > 146:
            a = ranges[-1] + 80
            b = min(j - 48, ranges[-1] + 136)
            val = score[a - 1 : b - 1].astype("f") + 0.055 * (np.arange(a, b) - a)
            ranges.append(a + int(np.argmin(val)))
        ranges.append(j)
        for k, (a, b) in enumerate(zip(ranges, ranges[1:])):
            blocks.append((max(i, a - 6), min(j, b + 6)))
    return blocks


def make_pose_db(source, path):
    """Each process gets an independent snapshot. Descriptor blobs are not needed for SfM."""
    pc.Database.open(path).close()
    with sqlite3.connect(path) as db:
        db.execute("ATTACH DATABASE ? AS src", (str(source),))
        for name in (
            "rigs",
            "rig_sensors",
            "cameras",
            "frames",
            "frame_data",
            "images",
            "pose_priors",
            "keypoints",
            "two_view_geometries",
        ):
            db.execute(f"INSERT INTO main.{name} SELECT * FROM src.{name}")
    db.close()


def solve_one(folder, dest, ix, a, b, fast=True, worker=0):
    pc.logging.minloglevel = 2
    names = sorted(json.loads((folder / "index.json").read_text(encoding="utf8")))
    target = dest / f"{ix:02d}"
    target.mkdir(parents=True, exist_ok=True)
    opt = pc.GlobalPipelineOptions()
    opt.num_threads = 4
    opt.random_seed = 24
    opt.image_names = names[a:b]
    opt.mapper.global_positioning.use_gpu = False
    opt.mapper.bundle_adjustment.ceres.use_gpu = False
    opt.mapper.ba_num_iterations = 1 if fast else 2
    if fast:
        opt.mapper.track_required_tracks_per_view = 320
        opt.mapper.bundle_adjustment.ceres.solver_options.max_num_iterations = 32
    opt.min_model_size = 5
    t = time.perf_counter()
    try:
        models = pc.global_mapping(
            dest / f"worker_{worker}.db", folder / "images", target, opt
        )
    except RuntimeError as ex:
        return ix, 0, [], str(ex)
    summary = [
        (
            m.num_reg_images(),
            m.num_points3D(),
            round(m.compute_mean_reprojection_error(), 3),
            round(list(m.cameras.values())[0].focal_length, 2),
        )
        for m in models.values()
    ]
    return ix, round(time.perf_counter() - t, 2), summary, None


def batch(folder, dest, index, batch_items):
    result = []
    for ix, a, b in batch_items:
        result.append(solve_one(folder, dest, ix, a, b, worker=index))
        print("pose", result[-1], flush=True)
    return result


def solve(folder, dest, blocks):
    dest.mkdir(exist_ok=False)
    count = min(len(blocks), 2)
    if count == 0:
        return
    jobs = [[] for _ in range(count)]
    size = [0] * count
    for i, (a, b) in sorted(enumerate(blocks), key=lambda x: x[1][0] - x[1][1]):
        k = size.index(min(size))
        jobs[k].append((i, a, b))
        size[k] += b - a
    make_pose_db(folder / "colmap.db", dest / "worker_0.db")
    if count == 2:
        shutil.copyfile(dest / "worker_0.db", dest / "worker_1.db")
    results = []
    if count == 1:
        results = batch(folder, dest, 0, jobs[0])
    else:
        with cf.ProcessPoolExecutor(max_workers=count) as pool:
            tasks = [
                pool.submit(batch, folder, dest, i, group)
                for i, group in enumerate(jobs)
            ]
            for task in cf.as_completed(tasks):
                results.extend(task.result())
    for ix, elapsed, summary, error in results:
        if not summary:
            print("Retrying pose", ix, error, flush=True)
            print(
                solve_one(folder, dest, ix, *blocks[ix], fast=False, worker=0),
                flush=True,
            )
    for worker in range(count):
        (dest / f"worker_{worker}.db").unlink(missing_ok=True)
