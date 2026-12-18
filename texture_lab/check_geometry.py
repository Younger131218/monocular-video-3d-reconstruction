"""Paired ray tests for appended faces. Keep unchanged geometry on exactly the same rays."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from compare import Model
from repair import holdout, load_job
from retouch import o3, read
from surfaces import edge_counts


def original_intact(base, model):
    for path in base.iterdir():
        if path.name not in ('roof.obj', 'roof.mtl') and not path.name.startswith(('photos', 'video_')):
            continue
        with (model / path.name).open('rb') as candidate, path.open('rb') as source:
            while chunk := source.read(2**20):
                if chunk != candidate.read(len(chunk)):
                    raise ValueError('Original data changed: '+path.name)
            if path.suffix == '.png' and candidate.read(1):
                raise ValueError('Texture size changed')


def topology(model, patch):
    _, inv = np.unique(model.v, axis=0, return_inverse=True)
    f = inv.ravel()[model.faces]
    before, _, old = edge_counts(f[~patch], len(model.v))
    after, _, new = edge_counts(f, len(model.v))
    if (old > 2).sum() != (new > 2).sum():
        raise ValueError('Non-manifold edge count changed')
    return [len(before), len(after)]


class Layer:
    def __init__(self, o, model, mask):
        self.ids = np.flatnonzero(mask)
        self.model = model
        self.scene = o.t.geometry.RaycastingScene()
        if len(self.ids):
            self.scene.add_triangles(o.core.Tensor(model.v.astype('f')),
                                     o.core.Tensor(model.faces[self.ids].astype('uint32')))

    def cast(self, rays):
        if not len(self.ids):
            return np.full(rays.shape[:2], np.inf)
        self.result = self.scene.cast_rays(rays)
        return self.result['t_hit'].numpy()

    def color(self, select):
        if not select.any():
            return np.empty((0, 3), 'uint8')
        ids = self.ids[self.result['primitive_ids'].numpy()[select]]
        u, v = self.result['primitive_uvs'].numpy()[select].T
        uv = self.model.uv[ids]
        xy = (uv * np.stack([1-u-v, u, v], axis=1)[:, :, None]).sum(1)
        return self.model.sample(ids, xy)


def orbit(center, scale, w=920, h=520):
    eye = center + scale*np.array([.52, 1.44, .85])
    front = center-eye
    front /= np.linalg.norm(front)
    right = np.cross(front, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(front, right)
    y, x = np.indices((h, w))
    rays = front + ((x-w/2)/w)[:, :, None]*right + ((y-h/2)/w)[:, :, None]*down
    return np.concatenate([np.broadcast_to(eye, rays.shape), rays], axis=2).astype('f')


def preview(path, base, patch, old, changed):
    img = np.full((*old.shape, 3), [40, 33, 26], 'uint8')
    img[old] = base.color(old)
    new = img.copy()
    new[changed] = patch.color(changed)
    mask = np.rint(img*.45).astype('uint8')
    mask[changed] = [105, 228, 255]
    cv.imencode('.png', np.hstack([img, new, mask]))[1].tofile(str(path))


def compare(job, base, result, out, views):
    if any(out.is_relative_to(p) for p in (job, base, result)):
        raise ValueError('Use a separate output folder')
    model = result / 'Model'
    original_intact(base, model)
    poses, good, B, med, cell, _, _, depth = load_job(job)
    data = json.loads((result / 'geometry.json').read_text())
    m = Model(model)
    old_materials = sum(line.startswith('newmtl ') for line in (base / 'roof.mtl').read_text().splitlines())
    patch = m.mat >= old_materials
    if int((~patch).sum()) != data['original_faces'] or len(patch) != data['output_faces']:
        raise ValueError('Face count mismatch')
    boundary = topology(m, patch)
    if boundary[0]-boundary[1] != data['edges_closed']:
        raise ValueError('Boundary closure mismatch')
    out.mkdir(parents=True, exist_ok=False)
    o = o3()
    before, added = Layer(o, m, ~patch), Layer(o, m, patch)
    rows = []
    h, w = depth.shape[1:]
    y, x = np.indices((h, w))
    for i in holdout(good):
        p = poses[i]
        K, T = np.array(p['K']), np.array(p['T'])
        R, t = T[:3, :3], T[:3, 3]
        dirs = np.stack([(2*x+.5-K[0, 2])/K[0, 0], (2*y+.5-K[1, 2])/K[1, 1],
                         np.ones_like(x)], axis=2) @ R @ B.T
        origin = np.broadcast_to((-R.T@t-med)@B.T, dirs.shape)
        rays = o.core.Tensor(np.concatenate([origin, dirs], axis=2).astype('f'))
        z0, z1 = before.cast(rays), added.cast(rays)
        old = np.isfinite(z0)
        changed = z1 < z0
        ref = depth[i].astype('f')
        known = changed & (ref > 0)
        delta = ref[known]-z1[known]
        tol = np.maximum(2*cell, .032*z1[known])
        row = dict(view=int(i), original=int(old.sum()), filled=int((changed & ~old).sum()),
                   occluded=int((changed & old).sum()), known=int(known.sum()),
                   agreement=int((abs(delta) <= tol).sum()), conflict=int((delta > 1.5*tol).sum()))
        if changed.any():
            frame = cv.resize(read(job / 'images' / p['name']), (w, h), interpolation=cv.INTER_AREA)
            row['rgb_error_sum'] = float(abs(added.color(changed).astype('f')-frame[changed]).sum()/3)
            if (old & changed).any():
                row['replaced_rgb_error_sum'] = float(abs(before.color(old & changed).astype('f') -
                                                         frame[old & changed]).sum()/3)
                row['replacement_rgb_error_sum'] = float(abs(added.color(old & changed).astype('f') -
                                                           frame[old & changed]).sum()/3)
        rows.append(row)
        if i in views:
            preview(out / f'view_{i:04d}.png', before, added, old, changed)

    if data['estimated_id'] is not None:
        cap = m.v[m.faces[m.mat == m.mat.max()]].reshape(-1, 3)
        rays = o.core.Tensor(orbit((cap.min(0)+cap.max(0))/2, np.ptp(cap, axis=0).max()))
        z0, z1 = before.cast(rays), added.cast(rays)
        preview(out/'cap.png', before, added, np.isfinite(z0), z1 < z0)
    def total(key):
        return sum(r.get(key, 0) for r in rows)

    def ratio(num, den):
        return round(num/den, 4) if den else None

    old, filled, hidden = map(total, ['original', 'filled', 'occluded'])
    count = len(rows)*w*h
    summary = dict(original_bytes_preserved=True, boundary=boundary, views=len(rows),
                   hit_pct=[ratio(100*old, count), ratio(100*(old+filled), count)],
                   newly_hit_pixels=filled, replaced_pixels=hidden, changed_depth_known=total('known'),
                   agreement_pixels=total('agreement'), conflict_pixels=total('conflict'),
                   changed_rgb_mae=ratio(total('rgb_error_sum'), filled+hidden),
                   replaced_rgb_mae=[ratio(total(k), hidden) for k in
                                     ['replaced_rgb_error_sum','replacement_rgb_error_sum']])
    print(json.dumps(summary, indent=2))
    (out/'metrics.json').write_text(json.dumps(dict(summary=summary, views=rows), indent=2),
                                    encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ('job', 'result', 'output'):
        parser.add_argument(p, type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--preview', type=int, nargs='+', default=[])
    args = parser.parse_args()
    job = args.job.resolve()
    base = args.model.resolve() if args.model else job / 'baked/00_0/Model'
    compare(job, base, args.result.resolve(), args.output.resolve(), args.preview)
