"""Level exposure across actual UV seams without reassigning any faces."""
import argparse
import json
from pathlib import Path
import shutil
import time

import cv2 as cv
import numpy as np

from coherence import shared_edges
from retouch import load_model, read, parse


def paired_segments(faces, v, uv, mat):
    """Pairs of projected edge endpoints ordered by vertex id. Ignore creases."""
    a, b = shared_edges(faces)

    def ends(i, j):
        common = (faces[i, :, None] == faces[j, None, :]).any(2)
        order = np.argsort(np.where(common, faces[i], len(v)), axis=1)[:, :2]
        return uv[i[:, None], order] * 4096

    left, right = ends(a, b), ends(b, a)
    seam = (mat[a] != mat[b]) | (abs(left - right).max((1, 2)) > .01)
    tri = v[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    good = seam & ((normal[a] * normal[b]).sum(1) > .6)
    return left[good], right[good], mat[a[good]], mat[b[good]], int(seam.sum())


def samples(left, right, ma, mb):
    # Sample in both charts at the same world-edge parameter.
    length = np.maximum(*(np.linalg.norm(s[:, 1] - s[:, 0], axis=1) for s in (left, right)))
    counts = np.clip(np.ceil(length * 1.25), 1, 256).astype(int)
    ids = np.repeat(np.arange(len(counts)), counts)
    starts = np.cumsum(counts) - counts
    t = ((np.arange(len(ids)) - starts[ids] + .5) / counts[ids])[:, None]

    def side(x, m):
        p = x[ids, 0] + t * (x[ids, 1] - x[ids, 0]) - .5
        return p.astype('f'), m[ids]

    return side(left, ma), side(right, mb)


def bilinear(img, xy):
    x, y = np.clip(xy, 0, np.array(img.shape[1::-1]) - 1.001).T
    i, j = x.astype(int), y.astype(int)
    u, v = (x - i)[:, None], (y - j)[:, None]
    return ((1-v) * ((1-u)*img[j, i] + u*img[j, i+1]) +
            v * ((1-u)*img[j+1, i] + u*img[j+1, i+1])).astype('f')


def spread(img, xy, offsets):
    """Splat seam residuals then smooth the correction field, leaving the photo sharp."""
    h, w = img.shape[:2]
    xy = np.clip(xy, 0, np.array([w, h]) - 1.001)
    x, y = xy.astype(int).T
    u, v = (xy - xy.astype(int)).astype('f').T
    field = np.zeros((h, w, 4), 'f')
    for dx, dy, weight in [(0, 0, (1-u)*(1-v)), (1, 0, u*(1-v)),
                           (0, 1, (1-u)*v), (1, 1, u*v)]:
        for c in range(3):
            np.add.at(field[:, :, c], (y+dy, x+dx), weight * offsets[:, c])
        np.add.at(field[:, :, 3], (y+dy, x+dx), weight)
    # Two scales give a narrow correction at edges and a gentler interior falloff.
    wide = cv.GaussianBlur(field, (19, 19), 3.2)
    cv.GaussianBlur(field, (5, 5), .78, dst=field)
    for row in range(0, h, 128):
        near, far = field[row:row+128], wide[row:row+128]
        fine = near[:, :, :3] / (.10 + near[:, :, 3:])
        coarse = far[:, :, :3] / (.047 + far[:, :, 3:])
        patch = img[row:row+128]
        patch[:] = np.clip(np.rint(patch + .65 * fine + .35 * coarse), 0, 255).astype('uint8')


def level(v, faces, uv, mat, images):
    left, right, ma, mb, seams = paired_segments(faces, v, uv, mat)
    (p, a), (q, b) = samples(left, right, ma, mb)

    def colors(xy, ids):
        out = np.empty((len(ids), 3), 'f')
        for k, img in enumerate(images):
            sel = ids == k
            out[sel] = bilinear(img, xy[sel])
        return out

    delta = colors(q, b) - colors(p, a)
    # Extreme jumps are commonly silhouettes, occlusions or real material boundaries.
    residual = np.clip(delta * .5, -24, 24) / (1 + (abs(delta).mean(1, keepdims=True)/68)**2)
    for k, img in enumerate(images):
        i, j = a == k, b == k
        if np.any(i) or np.any(j):
            spread(img, np.vstack([p[i], q[j]]), np.vstack([residual[i], -residual[j]]))
    after = colors(q, b) - colors(p, a)
    return dict(seams=seams, treated_edges=len(left), samples=len(p),
                bilinear_seam_mae=[round(float(np.abs(d).mean()), 3) if len(d) else None
                                   for d in (delta, after)])


def original_layout(model, out):
    v, _, inverse, uv, groups = load_model(model)
    names = [k for k in groups if k.startswith('photos')]
    ids = np.concatenate([groups[k] for k in names])
    mat = np.repeat(np.arange(len(names)), [len(groups[k]) for k in names])
    images = [read(model / (k + '.png')) for k in names]
    if any(img.shape != (4096, 4096, 3) for img in images):
        raise ValueError('Expected 4K bridge atlases')
    stats = level(v, inverse[ids], uv[ids], mat, images)
    for fn in ['roof.obj', 'roof.mtl'] + [k + '.png' for k in groups if k not in names]:
        shutil.copyfile(model / fn, out / fn)
    for k, img in zip(names, images):
        cv.imencode('.png', img, [cv.IMWRITE_PNG_COMPRESSION, 3])[1].tofile(str(out / (k + '.png')))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    job, out = args.job.resolve(), args.output.resolve()
    if out.is_relative_to(job):
        parser.error('Use a new directory outside the input job')
    start = time.perf_counter()
    model = job / 'baked/00_0/Model'
    dest = out / 'Model'
    out.mkdir(parents=True, exist_ok=False)
    dest.mkdir()
    stats = original_layout(model, dest)
    check = parse(dest)
    stats.update(faces=check['triangles'], elapsed_s=round(time.perf_counter()-start, 2))
    report = json.dumps(stats, indent=2)
    print(report)
    (out / 'texture.json').write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
