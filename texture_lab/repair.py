"""Append conservative depth-supported surface patches to a bridge OBJ in a fresh folder."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.spatial import cKDTree

from retouch import Writer, load_model, parse, read
from objwriter import bake_mesh
from surfaces import candidates, edge_counts, evidence


def holdout(good):
    return good[np.rint(np.linspace(0, len(good)-1, min(len(good), 30))).astype(int)]


def load_job(job):
    cache = job / 'sweep/dense/00_0'
    poses = json.loads((cache / 'poses.json').read_text(encoding='utf-8'))
    if any(np.any(p['D']) for p in poses):
        raise ValueError('Only undistorted bridge jobs are supported')
    with np.load(cache / 'mesh.npz') as data:
        good, B, cell = data['good'], data['B'], float(data['cell'])
        med = np.median(data['v'], axis=0)
        mesh = (data['v']-med) @ B.T
        colors = data['c']*255
    depth = np.load(cache / 'depth.npy', mmap_mode='r')
    if len(poses) != len(depth) or not np.isfinite(cell) or cell <= 0:
        raise ValueError('Invalid depth stack or cell size')
    return poses, good, B, med, cell, mesh, colors, depth


def rim_color(model, groups, inv, uv, hole, colors):
    """Measure existing texture just inside the adjacent faces, with robust outlier limits."""
    close = np.full(len(colors), -1, 'i')
    close[hole.ring] = np.arange(len(hole.ring))
    samples = [[] for _ in hole.ring]
    for name, indices in groups.items():
        pos = close[inv[indices]]
        valid = (pos >= 0).sum(1) >= 2
        if not valid.any():
            continue
        img = read(model / (name+'.png'))
        h, w = img.shape[:2]
        for corners, ids in zip(uv[indices[valid]], pos[valid]):
            for corner, idx in zip(corners, ids):
                if idx >= 0:
                    x, y = ((corner*.78+corners.mean(0)*.22)*[w, h]).astype(int)
                    samples[idx].append(img[min(h-1,y), min(w-1,x), ::-1])
    base = colors[hole.ring]
    rgb = np.array([np.median(s, axis=0) if s else orig for s, orig in zip(samples, base)])
    center = np.median(rgb, axis=0)
    out = colors.copy()
    out[hole.ring] = np.clip(rgb, center-42, center+42)
    return out


def smooth_cap(v, colors, hole, cell):
    """Split long internal edges, fit heights without moving measured rim vertices."""
    ring = hole.ring
    pts = v[ring].copy()
    ids = {int(key): i for i, key in enumerate(ring)}
    faces = np.array([[ids[int(k)] for k in row] for row in hole.faces])
    for _ in range(12):
        e = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        pairs, freq = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
        length = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
        big = pairs[(freq == 2) & (length > 5*cell)]
        if not len(big):
            break
        mid = {tuple(pair): len(pts)+i for i, pair in enumerate(big)}
        pts = np.vstack([pts, pts[big].mean(1)])
        for (a, b), m in mid.items():
            use = np.flatnonzero((faces == a).any(1) & (faces == b).any(1))
            if len(use) != 2:
                raise ValueError('Interior split lost one of its incident faces')
            extra = faces[use].copy()
            faces[use] = np.where(faces[use] == b, m, faces[use])
            extra[extra == a] = m
            faces = np.vstack([faces, extra])
    center = v[ring].mean(0)
    inner = pts[len(ring):]
    # Extend the fitted plane with a smooth boundary residual. No height extrapolation.
    dist, idx = cKDTree(pts[:len(ring), :2]).query(inner[:, :2], k=min(len(ring), 8))
    weights = (dist+cell)**-2
    weights /= weights.sum(1, keepdims=True)
    normal = hole.normal
    residual = (v[ring]-center) @ normal
    height = (weights * residual[idx]).sum(1) * np.exp(-dist[:, 0]/(5*cell))
    inner[:, 2] = center[2] + (height - (inner[:, :2]-center[:2]) @ normal[:2])/normal[2]
    rgb = colors[ring]
    local = np.sum(rgb[idx] * weights[:, :, None], axis=1)
    mix = np.exp(-dist[:, :1]/(6*cell))
    inside = mix*local + (1-mix)*np.percentile(rgb, 65, axis=0)
    return pts, faces, np.vstack([rgb, inside])


class PatchWriter(Writer):
    """Append only, preserving the original OBJ and MTL as exact byte prefixes."""
    def __init__(self, folder, offset, materials, group):
        self.root = folder
        self.obj = (folder / 'roof.obj').open('a', encoding='ascii', newline='\n')
        self.mtl = (folder / 'roof.mtl').open('a', encoding='ascii', newline='\n')
        self.obj.write('\n')
        self.mtl.write('\n')
        self.offset, self.nf, self.parts = offset+1, 0, []
        self.maps = set(materials)
        self.group = group
        self.alias = {}

    def texture(self, name, image):
        k = 0
        while f'video_{k:02d}' in self.maps:
            k += 1
        self.alias[name] = f'video_{k:02d}'
        super().texture(self.alias[name], image)

    def add(self, group, mat, v, t, n, uv):
        super().add(self.group, self.alias[mat], v, t, n, uv)


def export(base, target, groups, count, v, colors, cell, supported, estimate, cap_colors):
    target.mkdir()
    for name in ['roof.obj', 'roof.mtl'] + [k+'.png' for k in groups]:
        shutil.copyfile(base / name, target / name)
    materials = set(groups)
    appended = {}
    for label, selection in [('depth_patch', supported), ('estimated_cap', estimate)]:
        if not selection:
            continue
        pts, rgb, norm, tris = [], [], [], []
        offset = 0
        for hole in selection:
            if label == 'estimated_cap':
                p, faces, col = smooth_cap(v, cap_colors, hole, cell)
            else:
                idx, inv = np.unique(hole.faces, return_inverse=True)
                p, faces, col = v[idx], inv.reshape(-1, 3), colors[idx]
            pts.append(p)
            rgb.append(col)
            norm.append(np.broadcast_to(hole.normal, p.shape))
            tris.append(faces+offset)
            offset += len(p)
        wr = PatchWriter(target, count, materials, label)
        try:
            bake_mesh(wr, np.vstack(pts), np.vstack(tris), np.vstack(norm), np.vstack(rgb))
        finally:
            wr.close()
        materials = wr.maps
        count = wr.offset-1
        appended[label] = dict(faces=wr.nf, material=list(wr.alias.values()))
    return appended


def run(job, base, out, cap_id=None):
    if out.is_relative_to(job) or out.is_relative_to(base):
        raise ValueError('The new folder must be outside both inputs')
    start = time.perf_counter()
    poses, good, B, med, cell, mesh, c, depth = load_job(job)
    training = np.setdiff1d(good, holdout(good))
    if len(training) < 3:
        raise ValueError('Need at least 33 usable frames to reserve 30 for evaluation')
    v, n, inv, uv, groups = load_model(base)
    f = inv[np.concatenate(list(groups.values()))]
    dist, nearest = cKDTree(mesh).query(v)
    if dist.max() > cell*.002:
        raise ValueError('Model and geometry cache do not match')
    holes, info = candidates(v, f, n, cell)
    stats = evidence(v, holes, B, med, poses, training, depth, cell)
    supported = [h for h, s in zip(holes, stats) if s['verified']]
    estimate = []
    if cap_id is not None:
        estimate = [h for h, s in zip(holes, stats) if s['id'] == cap_id and not s['verified']
                    and h.compactness >= .45 and h.area > 80 and s['conflict_fraction'] < .25]
        if len(estimate) != 1:
            raise ValueError('No unique compact, bounded estimate matches the requested ID')
    chosen = supported + estimate
    if chosen:
        joined = np.vstack([f]+[h.faces for h in chosen])
        boundary, _, counts = edge_counts(joined, len(v))
        if (len(boundary) != info['boundary_edges']-sum(len(h.ring) for h in chosen)
                or np.sum(counts > 2) != info['nonmanifold_edges']):
            raise ValueError('Candidate patches overlap or create non-manifold edges')
    out.mkdir(parents=True, exist_ok=False)
    colors = c[nearest]
    cap_colors = rim_color(base, groups, inv, uv, estimate[0], colors) if estimate else None
    added = export(base, out / 'Model', groups, len(uv), v, colors, cell, supported, estimate, cap_colors)
    check = parse(out / 'Model')
    if check['triangles'] != len(f)+sum(a['faces'] for a in added.values()):
        raise ValueError('Unexpected exported face count')
    info.update(original_faces=len(f), output_faces=check['triangles'], patches=added,
                supported_holes=len(supported), estimated_id=cap_id, training_views=len(training),
                edges_closed=sum(len(h.ring) for h in chosen), elapsed_s=round(time.perf_counter()-start, 2))
    for name, data in [('geometry', info), ('holes', stats)]:
        (out / (name+'.json')).write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, help='Optional texture-only Model folder from the same job')
    parser.add_argument('--estimate-id', type=int, help='Explicitly include one speculative cap for inspection')
    args = parser.parse_args()
    job = args.job.resolve()
    base = args.model.resolve() if args.model else job / 'baked/00_0/Model'
    run(job, base, args.output.resolve(), args.estimate_id)
