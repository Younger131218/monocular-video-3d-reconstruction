"""Compare original and candidate at identical hits. Save optional raw/render triptychs."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from coherence import shared_edges
from retouch import load_model, o3, read


def recommendation(summary):
    """Advisory only. Never publish or replace the original model."""
    mean, median, edge = (summary[k] for k in ('mean_mae', 'median_mae', 'edge_rgb_mae'))
    if (summary['geometry_identical'] and summary['views'] == 30 and
            summary['views_with_hits'] == 30 and mean[1] <= mean[0] and
            median[1] <= median[0] + .25 and edge[1] < .9 * edge[0]):
        return 'review_candidate'
    return 'keep_original'


class Model:
    def __init__(self, folder):
        self.v, self.n, inverse, uv, groups = load_model(folder)
        index = np.concatenate(list(groups.values()))
        faces = inverse[index]
        order = np.lexsort(faces.T[::-1])
        self.faces = faces[order]
        self.uv = uv[index[order]]
        self.mat = np.repeat(np.arange(len(groups)), [len(f) for f in groups.values()])[order]
        self.photo = np.array([k.startswith('photos') for k in groups])[self.mat]
        self.textures = [read(folder / (k + '.png')) for k in groups]

    def sample(self, ids, uv):
        color = np.empty((len(ids), 3), 'uint8')
        materials = self.mat[ids]
        for k, tile in enumerate(self.textures):
            m = materials == k
            h, w = tile.shape[:2]
            x, y = np.rint(uv[m] * [w, h] - .5).astype(int).T
            color[m] = tile[y.clip(0, h - 1), x.clip(0, w - 1)]
        return color

    def edge_difference(self, *, with_count=False):
        ids = np.flatnonzero(self.photo)
        a, b = shared_edges(self.faces[ids])
        a, b = ids[a], ids[b]
        if with_count and not len(a):
            return None, 0

        def midpoint(i, j):
            common = (self.faces[i, :, None] == self.faces[j, None, :]).any(axis=2)
            xy = (self.uv[i] * common[:, :, None]).sum(1) * .5
            return self.sample(i, xy).astype('f')

        error = round(float(np.abs(midpoint(a, b) - midpoint(b, a)).mean()), 3)
        return (error, len(a)) if with_count else error


def compare(job, candidate, output, preview, model_dir=None):
    model_dir = model_dir or job / 'baked/00_0/Model'
    if any(output.is_relative_to(p) for p in (job, candidate, model_dir)):
        raise ValueError('Use a separate directory for evaluation')
    output.mkdir(parents=True, exist_ok=False)
    cache = job / 'sweep/dense/00_0'
    poses = json.loads((cache / 'poses.json').read_text(encoding='utf-8'))
    with np.load(cache / 'mesh.npz') as mesh:
        B, good = mesh['B'].astype(float), mesh['good']
        med = np.median(mesh['v'].astype(float), axis=0)
    base, test = Model(model_dir), Model(candidate / 'Model')
    focus = (candidate/'regions.json').exists()
    regions = json.loads((candidate/'regions.json').read_text()) if focus else []
    local = [[] for _ in regions]
    for field in ('v', 'n', 'faces', 'photo'):
        if not np.array_equal(getattr(base, field), getattr(test, field)):
            raise ValueError(f'Geometry, normals or fallback membership changed: {field}')
    o = o3()
    scene = o.t.geometry.RaycastingScene()
    scene.add_triangles(o.core.Tensor(base.v.astype('f')), o.core.Tensor(base.faces.astype('uint32')))
    reserved = good[np.rint(np.linspace(0, len(good) - 1, min(len(good), 30))).astype(int)]
    rows = []
    for i in sorted(set(reserved) | set(preview)):
        p = poses[i]
        frame = read(job / 'images' / p['name'])
        h, w = frame.shape[:2]
        for scale in ([.5] if i in reserved else []) + ([1.] if i in preview else []):
            W, H = int(w * scale), int(h * scale)
            gt = cv.resize(frame, (W, H), interpolation=cv.INTER_AREA)
            K, T = np.array(p['K']), np.array(p['T'])
            R, t = T[:3, :3], T[:3, 3]
            y, x = np.indices((H, W))
            directions = np.stack([((x + .5) / scale - .5 - K[0, 2]) / K[0, 0],
                                   ((y + .5) / scale - .5 - K[1, 2]) / K[1, 1],
                                   np.ones_like(x)], axis=-1) @ R @ B.T
            directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
            origins = np.broadcast_to((-R.T @ t - med) @ B.T, directions.shape)
            rays = np.concatenate((origins, directions), axis=-1).astype('f')
            result = scene.cast_rays(o.core.Tensor(rays))
            ids = result['primitive_ids'].numpy()
            hit = ids < len(base.faces)
            tri = ids[hit]
            u, v = result['primitive_uvs'].numpy()[hit].T
            weights = np.stack([1 - u - v, u, v], axis=1)
            row = dict(view=int(i), hit=float(hit.mean()))
            if focus:
                masks = [test.mat[tri] == len(base.textures)+j for j in range(len(regions))]
                observations = [dict(view=int(i), count=int(mask.sum())) for mask in masks]
            panels = [gt]
            for label, model in [('original', base), ('candidate', test)]:
                xy = (model.uv[tri] * weights[:, :, None]).sum(1)
                colors = model.sample(tri, xy)
                row[label] = float(np.abs(colors.astype('f') - gt[hit]).mean()) if hit.any() else None
                if focus and scale == .5:
                    for obs, mask in zip(observations, masks):
                        if obs['count']:
                            obs[label] = float(abs(colors[mask].astype('f')-gt[hit][mask]).mean())
                if scale == 1:
                    image = np.zeros_like(gt)
                    image[hit] = colors
                    panels.append(image)
            if scale == 1:
                cv.imencode('.png', np.vstack(panels))[1].tofile(str(output / f'view_{i:04d}.png'))
            else:
                rows.append(row)
                if focus:
                    for region, obs, group in zip(regions, observations, local):
                        if obs['count'] and i != region['view']:
                            group.append(obs)
    errors = np.array([[r['original'], r['candidate']] for r in rows if r['original'] is not None])
    if not len(errors):
        raise ValueError('No mesh hits')
    summary = dict(geometry_identical=True, views=len(rows), views_with_hits=len(errors),
                   hit_pct=round(100 * float(np.mean([r['hit'] for r in rows])), 2),
                   mean_mae=errors.mean(0).round(3).tolist(),
                   median_mae=np.median(errors, axis=0).round(3).tolist(),
                   edge_rgb_mae=[base.edge_difference(), test.edge_difference()])
    if focus:
        summary['local_errors'] = []
        for region, group in zip(regions, local):
            count = sum(r['count'] for r in group)
            weighted = [round(sum(r[k]*r['count'] for r in group)/count, 3)
                        for k in ('original', 'candidate')] if count else None
            summary['local_errors'].append(dict(**region, pixels=count, mae=weighted))
        summary['recommendation'] = 'manual_review_only'
    else:
        summary['recommendation'] = recommendation(summary)
    print(json.dumps(summary, indent=2))
    (output / 'metrics.json').write_text(json.dumps(dict(summary=summary, views=rows, local=local), indent=2),
                                         encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ['job', 'candidate', 'output']:
        parser.add_argument(path, type=Path)
    parser.add_argument('--preview', type=int, nargs='+', default=[])
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    compare(args.job.resolve(), args.candidate.resolve(), args.output.resolve(), args.preview,
            args.model.resolve() if args.model else None)
