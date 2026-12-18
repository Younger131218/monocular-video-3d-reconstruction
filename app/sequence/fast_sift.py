"""Classical OpenCV SIFT features in COLMAP pixel coordinates. No learned weights."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import pycolmap as pc


def features(path, limit):
    frame = cv.imdecode(
        np.fromfile(path, dtype=np.uint8),
        cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION,
    )
    if frame is None:
        raise ValueError(f"Unreadable image {path.name}")
    sift = cv.SIFT_create(
        nfeatures=limit, contrastThreshold=0.02, enable_precise_upscale=True
    )
    points, desc = sift.detectAndCompute(frame, None)
    if not points:
        return np.empty((0, 2), "f"), np.empty((0, 128), np.uint8)
    # OpenCV's pixel centers start at (0,0), COLMAP's at (0.5,0.5).
    xy = cv.KeyPoint_convert(points) + np.float32(0.5)
    desc /= np.maximum(1, desc.sum(axis=1, keepdims=True))
    np.sqrt(desc, out=desc)
    root = np.rint(desc * 512.0).clip(0, 255).astype(np.uint8)
    return xy, root


def extract(dbfile, folder, names, reader, limit, threads=8):
    # Never mix extractors in a job. Adaptive frames keep the same camera and descriptor convention.
    names = sorted(names)
    if not names:
        return
    if not dbfile.exists():
        pc.Database.open(dbfile).close()
    pc.import_images(
        dbfile,
        folder,
        camera_mode=pc.CameraMode.SINGLE,
        image_names=names,
        options=reader,
    )
    db = pc.Database.open(dbfile)
    previous = cv.getNumThreads()
    try:
        ids = {image.name: image.image_id for image in db.read_all_images()}
        if not set(names).issubset(ids):
            raise ValueError("COLMAP image registration incomplete")
        cv.setNumThreads(1)
        with ThreadPoolExecutor(threads) as pool, pc.DatabaseTransaction(db):
            # Bound temporary descriptor memory even on a long video. Only one SQLite writer.
            for start in range(0, len(names), 4 * threads):
                batch = names[start : start + 4 * threads]
                pending = [pool.submit(features, folder / key, limit) for key in batch]
                for key, future in zip(batch, pending):
                    xy, values = future.result()
                    db.write_keypoints(ids[key], xy)
                    desc = pc.FeatureDescriptors(pc.FeatureExtractorType.SIFT, values)
                    db.write_descriptors(ids[key], desc)
    finally:
        cv.setNumThreads(previous)
        db.close()
