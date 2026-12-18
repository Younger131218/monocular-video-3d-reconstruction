"""Repack used UV islands at cached camera resolution, then level their seams."""
import argparse
import json
import os
from pathlib import Path
import time

import cv2 as cv
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from retouch import Writer, layout, load_model, offset, parse, project, read, slots
from seams import level


def pack(sizes, side=4096):
    """First-fit decreasing-height shelves. Return atlas, x and y per box."""
    if np.any(sizes <= 0) or np.max(sizes) > side:
        raise ValueError('Invalid island extent')
    shelves, heights = [], []
    result = np.empty((len(sizes), 3), 'i')
    for i in np.lexsort((-sizes[:, 0], -sizes[:, 1])):
        w, h = sizes[i]
        for row in shelves:
            if row[1] + w <= side:
                break
        else:
            k = next((k for k, y in enumerate(heights) if y+h <= side), len(heights))
            if k == len(heights):
                heights.append(0)
            row = [k, 0, heights[k]]
            shelves.append(row)
            heights[k] += h
        result[i] = row
        row[1] += w
    return result


def islands(faces, xy, labels, padding):
    n = len(xy)
    edges = (faces.ravel(), np.roll(faces, -1, axis=1).ravel())
    graph = csr_matrix((np.ones(faces.size, 'i'), edges), shape=(n, n))
    _, part = connected_components(graph, directed=False)
    _, first, component = np.unique(part[faces[:, 0]], return_index=True, return_inverse=True)
    component = component.ravel()
    source = labels[first]
    if not np.array_equal(source[component], labels):
        raise ValueError('UV island spans multiple camera slots')
    low = np.full((len(first), 2), np.inf)
    high = -low
    np.minimum.at(low, component, xy[faces].min(1))
    np.maximum.at(high, component, xy[faces].max(1))
    start = np.floor(low).astype(int) - padding
    sizes = np.ceil(high).astype(int) + padding - start
    destinations = pack(sizes)
    placed = xy[faces] + (destinations[:, 1:] - start)[component, None, :]
    return source, start, sizes, destinations, placed / 4096, destinations[component, 0]


def native_tile(raw, tile, gain):
    """Use original high frequencies, retaining the base atlas' exposure and shading."""
    if raw.shape == tile.shape:
        return tile
    w, h = raw.shape[1::-1]
    small = cv.resize(raw, tile.shape[1::-1], interpolation=cv.INTER_AREA)
    smooth = cv.resize(small, (w, h), interpolation=cv.INTER_CUBIC)
    full = cv.resize(tile, (w, h), interpolation=cv.INTER_CUBIC)
    # Favor crossing gradients (e.g. small glyphs) over long, uncertain silhouettes.
    gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
    edges = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((3, 3), 'uint8'))
    corner = cv.cornerMinEigenVal(gray, blockSize=7)
    texture = np.clip(corner / .003, 0, 1)
    mask = np.clip((edges.astype('f') - 15) / 55, 0, 1) * texture
    detail = raw.astype('f') - smooth
    correction = smooth.astype('f') - full
    fine = correction - cv.GaussianBlur(correction, (0, 0), 1.5)
    linear = cv.resize(tile, (w, h), interpolation=cv.INTER_LINEAR).astype('f')
    base = linear + texture[:, :, None] * (full - linear)
    result = base + gain * mask[:, :, None] * np.clip(detail + .45 * fine, -32, 32)
    return np.clip(np.rint(result), 0, 255).astype('uint8')


def build(job, gain):
    model = job / 'baked/00_0/Model'
    cache = job / 'sweep/dense/00_0'
    meta = json.loads((cache / 'export.json').read_text(encoding='utf-8'))
    poses = json.loads((cache / 'poses.json').read_text(encoding='utf-8'))
    with np.load(cache / 'mesh.npz') as data:
        good, B, med = data['good'], data['B'], np.median(data['v'], axis=0)
    count = meta['selected_photos']
    selected = good[np.rint(np.linspace(0, len(good)-1, count)).astype(int)]
    cams = [poses[i] for i in selected]
    w, h = read(job / 'images' / cams[0]['name']).shape[1::-1]
    grid = layout(w, h)
    tw, th = grid[-2:]
    v, n, inv, uv, groups = load_model(model)
    photos = {int(k.split('_')[-1]) if '_' in k else 0: k for k in groups if k.startswith('photos')}
    f = np.concatenate([groups[k] for k in photos.values()])
    labels = np.concatenate([slots(uv[groups[k]], i, grid) for i, k in photos.items()])
    if labels.min() < 0 or labels.max() >= count or len(f) != meta['photos']:
        raise ValueError('Invalid bridge slot count')
    world = v @ B + med
    xy = np.zeros_like(uv)
    for k in np.unique(labels):
        if np.any(cams[k]['D']):
            raise ValueError('Expected undistorted bridge cameras')
        idx = np.unique(f[labels == k])
        projected, z = project(world[inv[idx]], cams[k])
        local = (uv[idx]*4096 - offset(k, grid)) * [w/tw, h/th]
        if (np.any(z <= 0) or abs(local - projected).max() > .2 or
                np.any(local < 0) or np.any(local > [w, h])):
            raise ValueError(f'Source projection mismatch in slot {k}')
        xy[idx] = local
    pad = 12
    source, start, sizes, places, new_uv, mat = islands(f, xy, labels, pad)
    canvases = [np.zeros((4096, 4096, 3), 'uint8') for _ in range(int(mat.max())+1)]
    for i, name in photos.items():
        original = read(model / (name + '.png'))
        for k in np.unique(source[source // 28 == i]):
            x, y = offset(k, grid)
            tile = original[y:y+th, x:x+tw]
            raw = read(job / 'images' / cams[k]['name'])
            if raw.shape[:2] != (h, w):
                raise ValueError('Variable frame size')
            image = cv.copyMakeBorder(native_tile(raw, tile, gain), pad, pad, pad, pad, cv.BORDER_REPLICATE)
            for j in np.flatnonzero(source == k):
                a, dx, dy = places[j]
                sx, sy = start[j] + pad
                width, height = sizes[j]
                canvases[a][dy:dy+height, dx:dx+width] = image[sy:sy+height, sx:sx+width]
    stats = level(v, inv[f], new_uv, mat, canvases)
    wr = Writer()
    for i, canvas in enumerate(canvases):
        name = f'photos_{i:02d}'
        wr.texture(name, canvas)
        use = mat == i
        idx, first, indices = np.unique(f[use], return_index=True, return_inverse=True)
        wr.add('scene', name, v[inv[idx]], indices.reshape(-1, 3), n[inv[idx]],
               new_uv[use].reshape(-1, 2)[first])
    for name, idx in groups.items():
        if name.startswith('video_'):
            wr.texture(name, read(model / (name + '.png')))
            vert = inv[idx.ravel()]
            wr.add('video', name, v[vert], np.arange(idx.size).reshape(-1, 3), n[vert], uv[idx.ravel()])
    wr.close()
    stats.update(source_size=[w, h], original_tile=[tw, th], islands=len(source),
                 photo_atlases=[len(photos), len(canvases)], gain=gain, faces=meta['faces'])
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gain', type=float, default=.7)
    args = parser.parse_args()
    job, out = args.job.resolve(), args.output.resolve()
    if out.is_relative_to(job) or not 0 <= args.gain <= 1:
        parser.error('Use a separate new directory and gain in [0,1]')
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    original = Path.cwd()
    try:
        os.chdir(out)
        stats = build(job, args.gain)
        check = parse(Path('result'))
        if stats['faces'] != check['triangles']:
            raise ValueError('Unexpected face count')
        Path('result').rename('Model')
    finally:
        os.chdir(original)
    stats.update(elapsed_s=round(time.perf_counter() - start, 2))
    report = json.dumps(stats, indent=2)
    print(report)
    (out / 'texture.json').write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
