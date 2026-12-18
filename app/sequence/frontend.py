"""Non-neural frontend for long handheld sequences."""

from types import SimpleNamespace

import pycolmap as pc
import sfm
from matchstage import pairs


def compute(src, out, mark, fps=3.33, limit=2600, frame_window=None, fast=False):
    a = SimpleNamespace(
        mode="video",
        source=src,
        res=1280,
        fps=fps,
        diff=2.0,
        threads=8,
        frame_window=frame_window,
    )
    log = {}
    folder, files, size, scale = sfm.inputs(a, out, log)
    log["sampled_size"] = list(size)
    mark("decode")
    print("sampled", len(files), "from", log["frames_read"], flush=True)
    pc.logging.minloglevel = 2
    dbfile = out / "colmap.db"
    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    reader.default_focal_length_factor = 0.85
    log["features"] = "opencv_rootsift" if fast else "colmap_sift"
    if fast:
        from fast_sift import extract

        extract(dbfile, folder, files, reader, limit, a.threads)
    else:
        ext = pc.FeatureExtractionOptions()
        ext.num_threads = a.threads
        ext.sift.max_num_features = limit
        ext.sift.first_octave = -1
        pc.extract_features(
            dbfile,
            folder,
            camera_mode=pc.CameraMode.SINGLE,
            reader_options=reader,
            extraction_options=ext,
            device=pc.Device.cpu,
        )
    mark("feature")
    log["match_counts"] = pairs(
        dbfile, [1, 2, 3, 4, 5, 7, 10, 14, 20, 30, 45, 65], mark
    )
    return log
