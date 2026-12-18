"""Increase sampling only around discontinuities in the verified view graph."""

import json

import cv2 as cv
import pycolmap as pc
from matchstage import pairs
from segments import breaks, support
from sfm import resize


def refine(src, job, mark, inp):
    M, rank = support(job)
    blocks = breaks(M, rank)
    idx = json.loads((job / "index.json").read_text())
    names = sorted(idx)
    frames = [int(idx[name].removeprefix("frame_")) for name in names]
    # Insert views across weak cuts. Maintain the primary image IDs in the database.
    cuts = {a for a, b in blocks if a > 0 and any(end == a for _, end in blocks)}
    links = set()
    for a in cuts:
        links.update(range(max(0, a - 4), min(len(names) - 1, a + 4)))
    for a, b in blocks:
        if b - a < 15:
            links.update(range(max(0, a - 4), min(len(names) - 1, b + 3)))
    todo = {}
    for k in sorted(links):
        left, right = frames[k : k + 2]
        if right - left < 4:
            continue
        for add in (1, 2):
            at = round(left + (right - left) * add / 3)
            todo[at] = f"{names[k][:-4]}_{add}.jpg"
    if not todo or inp["fps_input"] < 6:
        return blocks
    cap = cv.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("Cannot resample video")
    added = set()
    try:
        cursor = -1
        for at, name in sorted(todo.items()):
            if cursor < 0 or at - cursor > 45:
                if not cap.set(cv.CAP_PROP_POS_FRAMES, at):
                    continue
                cursor = int(round(cap.get(cv.CAP_PROP_POS_FRAMES)))
            while cursor < at and cap.grab():
                cursor += 1
            if cursor != at:
                continue
            ok, im = cap.read()
            cursor += 1
            if not ok:
                continue
            cv.imencode(".jpg", resize(im, 1280), [cv.IMWRITE_JPEG_QUALITY, 94])[
                1
            ].tofile(str(job / "images" / name))
            idx[name] = f"frame_{at}"
            added.add(name)
    finally:
        cap.release()
    if not added:
        return blocks
    newnames = sorted(idx)
    sorted_index = {k: idx[k] for k in newnames}
    (job / "index.json").write_text(json.dumps(sorted_index, indent=1), encoding="utf8")
    dbfile = job / "colmap.db"
    db = pc.Database.open(dbfile)
    reader = pc.ImageReaderOptions()
    reader.existing_camera_id = db.read_all_cameras()[0].camera_id
    db.close()
    if inp.get("features") == "opencv_rootsift":
        from fast_sift import extract

        extract(dbfile, job / "images", added, reader, 2600)
    else:
        opt = pc.FeatureExtractionOptions()
        opt.num_threads = 8
        opt.sift.max_num_features = 2600
        opt.sift.first_octave = -1
        pc.extract_features(
            dbfile,
            job / "images",
            image_names=sorted(added),
            reader_options=reader,
            extraction_options=opt,
            device=pc.Device.cpu,
        )
    counts = pairs(dbfile, [1, 2, 3, 4, 5, 7, 9, 12, 15], lambda k: None, added=added)
    inp["extra_pairs"] = counts
    inp["primary_selected"] = len(names)
    inp["selected"] = len(newnames)
    inp["additional"] = len(added)
    where = {k: i for i, k in enumerate(newnames)}
    enhanced = []
    for a, b in blocks:
        start, stop = a, b
        if b - a < 15:
            start = max(0, a - 4)
            stop = min(len(names), b + 4)
        else:
            if a in cuts:
                start = max(0, a - 2)
            if b in cuts:
                stop = min(len(names), b + 2)
        enhanced.append(
            (
                where[names[start]],
                where[names[stop]] if stop < len(names) else len(newnames),
            )
        )
    print("Adaptive sampling", len(added), "extra views", flush=True)
    mark("adaptive")
    return enhanced
