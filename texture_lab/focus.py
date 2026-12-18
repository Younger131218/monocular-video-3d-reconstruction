"""Use one visible original camera per manually identified detail region."""
import argparse
import json
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np

from repair import load_job, holdout
from seams import bilinear
from retouch import load_model, o3, parse, project, read


def select(scene, o, world, faces, pose, depth, rect):
    a, b, c, d = rect
    h, w = depth.shape
    if not 0 <= a < c <= 2*w or not 0 <= b < d <= 2*h:
        raise ValueError('Region outside cached frame')
    proj, z = project(world, pose)
    xy = proj[faces]
    center = xy.mean(1)
    visible = ((center > [a, b]) & (center < [c, d])).all(1)
    visible &= (z[faces] > 0).all(1) & ((xy > 2) & (xy < [2*w-2, 2*h-2])).all((1, 2))
    ab, ac = xy[:, 1]-xy[:, 0], xy[:, 2]-xy[:, 0]
    visible &= ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0] < -.1
    ids = np.flatnonzero(visible)
    tri = world[faces[ids]]
    mid = tri.mean(1, keepdims=True)
    pts = np.concatenate([mid, .84*tri+.16*mid], axis=1)
    px, distance = project(pts, pose)
    x, y = (px/2).astype(int).transpose(2, 0, 1)
    dep = depth[y, x].astype('f')
    error = abs(dep/distance-1)
    keep = (error[:, 0] < .055) & ((dep == 0) | (error < .075)).all(1)
    T = np.array(pose['T'])
    origin = -T[:3, :3].T @ T[:3, 3]
    if len(ids):
        rays = np.concatenate([np.broadcast_to(origin, pts.shape), pts-origin], axis=2)
        hit = scene.cast_rays(o.core.Tensor(rays.astype('f')))['t_hit'].numpy()
        keep &= (abs(hit-1) < .002).all(1)
    return ids[keep], proj


def consensus(scene, o, job, poses, views, crop, lo, source, ids, model, groups, uv, src):
    """Estimate visible colors in the reference chart using other registered cameras."""
    p = poses[source]
    K, T = np.array(p['K']), np.array(p['T'])
    crop = cv.resize(crop, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)
    y, x = (np.indices(crop.shape[:2])+.5)/2-.5
    rays = np.stack([(x+lo[0]-K[0, 2])/K[0, 0], (y+lo[1]-K[1, 2])/K[1, 1],
                     np.ones_like(x)], axis=2) @ T[:3, :3]
    center = -T[:3, :3].T @ T[:3, 3]
    ans = scene.cast_rays(o.core.Tensor(np.concatenate([np.broadcast_to(center, rays.shape),
                                                       rays], axis=2).astype('f')))
    mask = np.isin(ans['primitive_ids'].numpy().astype('int64'), ids)
    points = center + rays[mask]*ans['t_hit'].numpy()[mask, None]
    if not len(points):
        return crop
    face = ans['primitive_ids'].numpy()[mask]
    u, v = ans['primitive_uvs'].numpy()[mask].T
    coords = (uv[src[face]] * np.stack([1-u-v, u, v], axis=1)[:, :, None]).sum(1)
    index = np.repeat(np.arange(len(groups)), [len(t) for t in groups.values()])[face]
    base = np.zeros_like(points, 'f')
    for j, name in enumerate(groups):
        use = index == j
        if use.any():
            image = read(model/(name+'.png'))
            base[use] = bilinear(image, coords[use]*image.shape[1::-1]-.5)
    norm = ans['primitive_normals'].numpy()[mask]
    def area(cam, origin):
        focal = cam['K'][0][0]
        z = project(points, cam)[1]
        return abs(((origin-points)*norm).sum(1))*focal**2/np.maximum(z,.001)**3
    ref = np.maximum(1., area(p, center))
    observations = [crop[mask].astype('f')]
    weights = [np.ones(len(points), 'f')]
    for k in views:
        if k == source:
            continue
        cam = poses[k]
        T = np.array(cam['T'])
        origin = -T[:3, :3].T @ T[:3, 3]
        xy, z = project(points, cam)
        xy -= .5
        valid = (z > 0) & (xy > 0).all(1)
        if not valid.any():
            continue
        probe = np.concatenate([np.broadcast_to(origin, points.shape), points-origin], axis=1)
        hits = scene.cast_rays(o.core.Tensor(probe.astype('f')))['t_hit'].numpy()
        valid &= abs(hits-1) < .0015
        if not valid.any():
            continue
        raw = read(job/'images'/cam['name'])
        valid &= (xy < np.array(raw.shape[1::-1])-1).all(1)
        color = np.zeros_like(points, 'f')
        color[valid] = bilinear(raw, xy[valid])
        observations.append(color)
        weights.append(np.clip(area(cam, origin)/ref, 0., 6.)*valid)
    stack = np.stack(observations)
    weights = np.stack(weights).astype('f')
    med = np.empty_like(base)
    for ch in range(3):
        values = stack[:, :, ch]
        order = np.argsort(values, axis=0)
        cum = np.cumsum(np.take_along_axis(weights, order, axis=0), axis=0)
        half = np.argmax(cum >= cum[-1]*.5, axis=0)
        columns = np.arange(len(points))
        med[:, ch] = values[order[half, columns], columns]
    rgb = base + .68*np.clip(med-base, -38, 38)
    result = crop.copy()
    result[mask] = np.rint(rgb).clip(0, 255)
    return result


def run(job, model, out, regions):
    if out.is_relative_to(job) or out.is_relative_to(model):
        raise ValueError('Use a fresh, separate output')
    poses, good, B, med, cell, mesh, _, depth = load_job(job)
    v, n, inv, uv, groups = load_model(model)
    world = v @ B + med
    from scipy.spatial import cKDTree
    if cKDTree(mesh).query(v)[0].max() > cell*.002:
        raise ValueError('Run local texturing before geometry repair, on a matching model')
    src = np.concatenate(list(groups.values()))
    faces = inv[src]
    photo = np.repeat([k.startswith('photos') for k in groups], [len(t) for t in groups.values()])
    o = o3()
    scene = o.t.geometry.RaycastingScene()
    scene.add_triangles(o.core.Tensor(world.astype('f')), o.core.Tensor(faces.astype('uint32')))
    changed = np.zeros(len(faces), bool)
    extras = []
    stats = []
    for i, *rect in regions:
        if not 0 <= i < len(poses):
            raise ValueError('Invalid frame index')
        ids, proj = select(scene, o, world, faces, poses[i], depth[i], rect)
        ids = ids[photo[ids] & ~changed[ids]]
        if not len(ids):
            raise ValueError(f'No supported photo faces at frame {i}, region {rect}')
        changed[ids] = True
        vertices, indices = np.unique(faces[ids], return_inverse=True)
        xy = proj[vertices]
        image = read(job / 'images' / poses[i]['name'])
        lo = np.maximum(np.floor(xy.min(0)).astype(int)-12, 0)
        hi = np.minimum(np.ceil(xy.max(0)).astype(int)+12, image.shape[1::-1])
        crop = image[lo[1]:hi[1], lo[0]:hi[0]]
        crop = consensus(scene, o, job, poses, np.setdiff1d(good, holdout(good)),
                         crop, lo, i, ids, model, groups, uv, src)
        coords = (xy-lo)/(hi-lo)
        extras.append((vertices, indices.reshape(-1, 3), coords, crop))
        stats.append(dict(view=i, rect=rect, faces=len(ids)))
    out.mkdir(parents=True, exist_ok=False)
    target = out/'Model'
    target.mkdir()
    orig_lines = (model / 'roof.obj').read_text(encoding='ascii').splitlines()
    fi = 0
    with (target / 'roof.obj').open('w', encoding='ascii', newline='\n') as obj:
        for line in orig_lines:
            if line.startswith('f '):
                fi += 1
                if changed[fi-1]:
                    continue
            obj.write(line+'\n')
    for k in groups:
        shutil.copyfile(model/(k+'.png'), target/(k+'.png'))
    shutil.copyfile(model/'roof.mtl', target/'roof.mtl')
    from repair import PatchWriter
    writer = PatchWriter(target, len(uv), groups, 'focus')
    try:
        for j, (verts, t, coords, image) in enumerate(extras):
            key = f'photos_{max([int(k[7:]) for k in writer.maps if k.startswith("photos_")]+[0])+1:02d}'
            from retouch import Writer
            Writer.texture(writer, key, image)
            Writer.add(writer, 'focus', key, v[verts], t, n[verts], coords)
    finally:
        writer.close()
    if parse(target)['triangles'] != len(faces):
        raise ValueError('Changed face count')
    (out/'regions.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--region', type=int, nargs=5, action='append', required=True,
                        metavar=('VIEW', 'X0', 'Y0', 'X1', 'Y1'))
    args = parser.parse_args()
    run(args.job.resolve(), args.model.resolve(), args.output.resolve(), args.region)
