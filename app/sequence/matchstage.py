import pycolmap as pc
from gpu_match import Matcher


def pairs(dbfile, gaps, mark, added=None):
    pc.logging.minloglevel = 2
    db = pc.Database.open(dbfile)
    images = sorted(db.read_all_images(), key=lambda v: v.name)
    handles = []
    cap = max(db.read_descriptors(i.image_id).data.shape[0] for i in images)
    if cap == 0:
        db.close()
        raise ValueError("No extractable SIFT features")
    matcher = Matcher(cap)
    try:
        for im in images:
            v = db.read_descriptors(im.image_id).data
            handles.append(matcher.upload(v) if len(v) else None)
        pairlist = dbfile.with_name("pairs.txt")
        n = 0
        nm = 0
        with pc.DatabaseTransaction(db), pairlist.open("w") as w:
            for gap in gaps:
                for i in range(len(images) - gap):
                    j = i + gap
                    if (
                        added
                        and images[i].name not in added
                        and images[j].name not in added
                    ):
                        continue
                    if handles[i] is None or handles[j] is None:
                        continue
                    m = matcher.match(handles[i], handles[j])
                    n += 1
                    if len(m) < 32:
                        continue
                    nm += 1
                    db.write_matches(images[i].image_id, images[j].image_id, m)
                    w.write(f"{images[i].name} {images[j].name}\n")
    finally:
        db.close()
        matcher.close()
    print(n, nm, "GPU pairs, with >=32 matches", flush=True)
    mark("gpu_match")
    if not nm and added:
        return {"tested": n, "submitted_for_verification": 0}
    if not nm:
        raise ValueError("No pairs with sufficient overlap")
    opt = pc.TwoViewGeometryOptions()
    opt.ransac.random_seed = 24
    pc.verify_matches(dbfile, pairlist, opt)
    mark("verify")
    return {"tested": n, "submitted_for_verification": nm}
