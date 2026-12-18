"""Offline, opt-in second pass on a completed bridge job. Always writes a new directory."""
import argparse
import json
import os
import re
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from base import o3
from objwriter import Writer
from validate import parse
from coherence import choose, proposals, restore_detail
from consensus import observations, correct


def read(path):
    img = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Cannot decode {path}')
    return img


def load_model(model):
    """Read the bridge Writer's shared v/vt/vn indices and weld exact duplicates."""
    lines = (model / 'roof.obj').read_text(encoding='ascii').splitlines()

    def values(prefix, dim):
        rows = (s[len(prefix):] for s in lines if s.startswith(prefix))
        return np.fromstring(' '.join(rows), sep=' ').reshape(-1, dim)

    v, n, uv = values('v ', 3), values('vn ', 3), values('vt ', 2)
    uv[:, 1] = 1 - uv[:, 1]
    groups = {}
    for line in lines:
        if line.startswith('usemtl '):
            name = line[7:]
            if not re.fullmatch(r'photos(?:_\d+)?|video_\d+', name):
                raise ValueError(f'Unsupported bridge material {name}')
            groups[name] = []
        elif line.startswith('f '):
            groups[name].append(line[2:])
    for name, rows in groups.items():
        stream = np.fromstring(' '.join(rows).replace('/', ' '), sep=' ', dtype='i').reshape(-1, 3, 3)
        if not np.all(stream == stream[:, :, :1]) or stream.min() <= 0 or stream.max() > len(v):
            raise ValueError('Expected bridge OBJ with matching position, normal and UV indices')
        groups[name] = stream[:, :, 0] - 1
    _, unique, inverse = np.unique(np.c_[v, n], axis=0, return_index=True, return_inverse=True)
    return v[unique], n[unique], inverse.ravel(), uv, groups


def layout(w, h):
    cols, tw, th, mw, mh = (4, 1000, 584, 960, 544) if w > h else (7, 584, 1000, 544, 960)
    scale = min(1., mw / w, mh / h)
    return cols, tw, th, round(w * scale), round(h * scale)


def offset(k, grid):
    cols, tw, th = grid[:3]
    return np.array([(k % 28 % cols) * tw + 16, (k % 28 // cols) * th + 16])


def slots(uv, atlas, grid):
    cols, tw, th = grid[:3]
    xy = uv.mean(1) * 4096
    return (atlas * 28 + np.floor(xy[:, 1] / th) * cols + np.floor(xy[:, 0] / tw)).astype('i')


def project(xyz, pose):
    T, K = np.asarray(pose['T']), np.asarray(pose['K'])
    pc = xyz @ T[:3, :3].T + T[:3, 3]
    z = pc[..., 2]
    xy = pc[..., :2] / np.maximum(z[..., None], 1e-6)
    return xy * K[[0, 1], [0, 1]] + K[:2, 2] + .5, z


def optimize(job, model, cache, meta, strength):
    v, n, inverse, uv, groups = load_model(model)
    poses = json.loads((cache / 'poses.json').read_text(encoding='utf-8'))
    dep = np.load(cache / 'depth.npy', mmap_mode='r')
    with np.load(cache / 'mesh.npz') as mesh:
        good, B, med = mesh['good'], mesh['B'], np.median(mesh['v'], axis=0)
    count = meta['selected_photos']
    selected = good[np.rint(np.linspace(0, len(good) - 1, count)).astype(int)]
    cams = [poses[i] for i in selected]
    if any(np.any(p['D']) for p in cams):
        raise ValueError('Only undistorted bridge cameras are supported')
    h, w = read(job / 'images' / cams[0]['name']).shape[:2]
    if dep.shape != (len(poses), h // 2, w // 2):
        raise ValueError('Unexpected depth size')
    grid = layout(w, h)
    size = np.array(grid[-2:])
    scale = size / [w, h]
    photos = {int(k.split('_')[-1]) if '_' in k else 0: k for k in groups if k.startswith('photos')}
    src = np.concatenate([groups[name] for name in photos.values()])
    faces = inverse[src]
    orig_uv = uv[src]
    old = np.concatenate([slots(uv[groups[name]], a, grid) for a, name in photos.items()])
    if len(old) != meta['photos'] or old.min() < 0 or old.max() >= count:
        raise ValueError('Export statistics or atlas layout mismatch')
    world = v @ B + med
    tri = world[faces]
    norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm /= np.linalg.norm(norm, axis=1, keepdims=True)
    center = tri.mean(1)
    support, (a, b) = proposals(faces, norm, old)
    o = o3()
    scene = o.t.geometry.RaycastingScene()
    all_faces = inverse[np.concatenate([src] + [f for k, f in groups.items() if k.startswith('video_')])]
    scene.add_triangles(o.core.Tensor(world.astype('f')), o.core.Tensor(all_faces.astype('uint32')))
    original_angle = np.empty(len(old))
    origins = []
    for k, cam in enumerate(cams):
        T = np.array(cam['T'])
        origin = -T[:3, :3].T @ T[:3, 3]
        origins.append(origin)
        ids = np.flatnonzero(old == k)
        if not len(ids):
            continue
        xy, _ = project(tri[ids], cam)
        if np.max(abs(xy * scale + offset(k, grid) - orig_uv[ids] * 4096)) > .1:
            raise ValueError(f'Camera/UV mismatch in slot {k}. Check job and bridge version.')
        r = origin - center[ids]
        original_angle[ids] = (r * norm[ids]).sum(1) / np.linalg.norm(r, axis=1)

    def quality(k, ids):
        xy, z = project(tri[ids], cams[k])
        tile = xy * scale
        valid = ((tile > 1.5) & (tile < size - 1.5)).all((1, 2)) & (z.min(1) > 0)
        u, t = tile[:, 1] - tile[:, 0], tile[:, 2] - tile[:, 0]
        valid &= abs(u[:, 0] * t[:, 1] - u[:, 1] * t[:, 0]) >= .018
        ray = center[ids] - origins[k]
        dist = np.linalg.norm(ray, axis=1)
        angle = -(ray * norm[ids]).sum(1) / np.maximum(dist, 1e-8)
        valid &= angle > np.maximum(.12, .65 * original_angle[ids])
        i = np.flatnonzero(valid)
        q = np.zeros(len(ids), 'f')
        if len(i):
            # Depth samples at centroid and three interior points guard silhouettes.
            pts = tri[ids[i]]
            mid = pts.mean(1, keepdims=True)
            samples = np.concatenate([mid, .75 * pts + .25 * mid], axis=1)
            px, depth = project(samples, cams[k])
            x, y = (px / 2).astype(int).transpose(2, 0, 1)
            observed = dep[selected[k], y, x].astype('f')
            err = np.abs(observed / depth - 1.)
            safe = (err[:, 0] < .05) & ((observed == 0) | (err < .07)).all(1)
            rays = np.concatenate([np.broadcast_to(origins[k], samples.shape), samples - origins[k]], axis=2)
            hit = scene.cast_rays(o.core.Tensor(rays.astype('f')))['t_hit'].numpy()
            safe &= (np.abs(hit - 1.) < .003).all(1)
            q[i] = safe * angle[i] ** .7 / (1 + (err[:, 0] / .04) ** 2)
        keep = old[ids] == k
        q[keep] = np.maximum(.25, original_angle[ids[keep]]) ** .7
        return q

    new = choose(support, old, quality)
    out_uv = orig_uv.copy()
    for k in np.unique(new):
        ids = np.flatnonzero((new == k) & (old != k))
        xy, _ = project(tri[ids], cams[k])
        out_uv[ids] = (xy * scale + offset(k, grid)) / 4096

    canvases = {a: read(model / (name + '.png')) for a, name in photos.items()}
    samples, accept = observations(scene, o, poses, good, job / 'images',
                                   orig_uv.astype('f'), old, out_uv.astype('f'), new, canvases, read)
    new[~accept] = old[~accept]
    out_uv[~accept] = orig_uv[~accept]
    wr = Writer()
    for atlas, name in photos.items():
        canvas = canvases.pop(atlas)
        ids = np.flatnonzero(new // 28 == atlas)
        if not len(ids):
            continue
        if strength:
            for k in np.unique(new[ids]):
                raw = read(job / 'images' / cams[k]['name'])
                raw = cv.resize(raw, tuple(size), interpolation=cv.INTER_AREA)
                x, y = offset(k, grid)
                tile = canvas[y:y + size[1], x:x + size[0]]
                tile[:] = restore_detail(tile, raw, strength)
                canvas[y-12:y+size[1]+12, x-12:x+size[0]+12] = cv.copyMakeBorder(
                    tile, 12, 12, 12, 12, cv.BORDER_REPLICATE)
        correct(canvas, samples.pop(atlas, []))
        wr.texture(name, canvas)
        packed = faces[ids] + new[ids, None].astype('int64') * len(v)
        unique, first, indices = np.unique(packed, return_index=True, return_inverse=True)
        verts = unique % len(v)
        wr.add('scene', name, v[verts], indices.reshape(-1, 3), n[verts], out_uv[ids].reshape(-1, 2)[first])
    for name, idx in groups.items():
        if name.startswith('video_'):
            wr.texture(name, read(model / (name + '.png')))
            verts = inverse[idx.ravel()]
            wr.add('video', name, v[verts], np.arange(idx.size).reshape(-1, 3), n[verts], uv[idx.ravel()])
    wr.close()
    return dict(changed_faces=int(np.sum(old != new)), shared_edges=len(a),
                seams_before=int(np.sum(old[a] != old[b])), seams_after=int(np.sum(new[a] != new[b])),
                photos=len(old), fallback=meta['fallback'], detail=strength)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--detail', type=float, default=.65)
    args = parser.parse_args()
    job, out = args.job.resolve(), args.output.resolve()
    if out.is_relative_to(job) or not 0 <= args.detail <= 1:
        parser.error('Use a new output directory outside the source job and --detail in [0, 1]')
    cache = job / 'sweep/dense/00_0'
    model = job / 'baked/00_0/Model'
    meta = json.loads((cache / 'export.json').read_text(encoding='utf-8'))
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    prior = Path.cwd()
    try:
        os.chdir(out)
        stats = optimize(job, model, cache, meta, args.detail)
        check = parse(Path('result'))
        if check['triangles'] != meta['faces']:
            raise ValueError('Unexpected face count')
        Path('result').rename('Model')
    finally:
        os.chdir(prior)
    stats.update(faces=check['triangles'], elapsed_s=round(time.perf_counter() - start, 2))
    report = json.dumps(stats, indent=2)
    (out / 'texture.json').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
