"""Local tangent-plane patches, with one depth-checked source photo per patch."""
from dataclasses import dataclass
from itertools import chain

import numpy as np
import shapely as shp
from scipy.spatial import cKDTree

from retouch import o3, project, read
from surfaces import Hole, cross_z, edge_counts


@dataclass
class Patch(Hole):
    open_top: bool

    @property
    def edges_closed(self):
        # A U-shaped path consumes n-1 directed edges and adds one new top edge.
        return len(self.ring) - (2 if self.open_top else 0)


def top_notches(points, boundary):
    """Trace only downward U-shaped paths with aligned, nearly level shoulders."""
    a, b = boundary.T
    n = len(points)
    simple = (np.bincount(a, minlength=n) == 1) & (np.bincount(b, minlength=n) == 1)
    prev, nxt = np.full(n, -1), np.full(n, -1)
    prev[b], nxt[a] = a, b
    step = points[nxt] - points
    direction = step / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-12)
    starts = simple & (direction[:, 2] < -.55) & (abs(direction[prev, 2]) < .3)
    for start in np.flatnonzero(starts):
        path = [start]
        current = nxt[start]
        bottom = 0.
        while simple[current] and current != start and len(path) < 240:
            path.append(current)
            delta = points[current] - points[start]
            bottom = min(bottom, delta[2])
            width = np.linalg.norm(delta)
            if width > 120 or delta[2] > 2:
                break
            if (len(path) >= 4 and 2 <= width <= 48 and -bottom >= .75*width
                    and abs(delta[2]) <= min(2., .15*width)
                    and direction[prev[current], 2] > .55
                    and delta @ direction[prev[start]] > .85*width
                    and delta @ direction[current] > .85*width):
                along = (points[path] - points[start]) @ delta/width
                if along.min() >= -2 and along.max() <= width+2:
                    yield np.array(path)
                break
            current = nxt[current]


def oriented_rings(points, boundary):
    """Split branching boundaries in three projections. Accept only actual directed mesh edges."""
    directed = set(map(tuple, boundary))
    indices = np.unique(boundary)
    seen = set()
    for axis in (2, 0, 1):
        xy = points[:, [(axis+1) % 3, (axis+2) % 3]]
        lookup = {}
        for i in indices:
            key = tuple(xy[i])
            lookup[key] = i if key not in lookup else -1
        lines = xy[boundary]
        nonzero = (lines[:, 0] != lines[:, 1]).any(1)
        for poly in shp.get_parts(shp.polygonize(shp.linestrings(lines[nonzero]))):
            if poly.area < 1 or len(poly.exterior.coords) > 321:
                continue
            ring = np.array([lookup[p] for p in list(poly.exterior.coords)[:-1]])
            key = tuple(sorted(ring))
            if key in seen or ring.min() < 0 or len(set(ring)) != len(ring):
                continue
            if (ring[0], ring[1]) not in directed:
                ring = ring[::-1]
            if all(pair in directed for pair in zip(ring, np.roll(ring, -1))):
                seen.add(key)
                yield ring


def planar_holes(v, faces, normals, cell, top_gaps=False):
    """Test each 3D boundary in its own plane, including walls viewed edge-on in XY."""
    boundary, keys, counts = edge_counts(faces, len(v))
    info = dict(boundary_edges=len(boundary), nonmanifold_edges=int((counts > 2).sum()), loops=0)
    points = v / cell
    centers = points[faces].mean(1)
    tree = cKDTree(centers)
    result = []
    closed = ((r, False) for r in oriented_rings(points, boundary))
    notches = ((r, True) for r in top_notches(points, boundary)) if top_gaps else ()
    used = set()
    for ring, open_top in chain(closed, notches):
        info['loops'] += 1
        if open_top:
            a, b = sorted([int(ring[0]), int(ring[-1])])
            key = a*len(v)+b
            pos = np.searchsorted(keys, key)
            if pos < len(keys) and keys[pos] == key:
                continue
        origin = points[ring].mean(0)
        pts = points[ring] - origin
        radius = np.linalg.norm(pts, axis=1).max()
        if radius > 90:
            continue
        _, s, axes = np.linalg.svd(pts, full_matrices=False)
        rms = s[-1]/np.sqrt(len(ring))
        if s[1] < .25 or rms > .5 or np.max(abs(pts @ axes[2])) > 1.8:
            continue
        alignment = normals[ring].mean(0) @ axes[2]
        if abs(alignment) < .55:
            continue
        normal = axes[2]*np.sign(alignment)
        if open_top and abs(normal[2]) > .35:
            continue
        basis = np.stack([axes[0], np.cross(normal, axes[0])])
        uv = pts @ basis.T
        shape = shp.Polygon(uv)
        # The existing edge direction must be clockwise in a right-handed tangent frame.
        if not shape.is_valid or not 3 <= shape.area <= 4800 or shp.is_ccw(shape.exterior):
            continue
        near = centers[tree.query_ball_point(origin, radius+2)] - origin
        local = near[abs(near @ normal) < 1.5] @ basis.T
        if shp.contains_xy(shape, *local.T).any():
            continue
        lookup = dict(zip(map(tuple, uv), ring))
        triangles = shp.get_parts(shp.constrained_delaunay_triangles(shape))
        if len(triangles) != len(ring)-2:
            continue
        new = np.array([[lookup[p] for p in list(t.exterior.coords)[:3]] for t in triangles])
        a, b, c = points[new].transpose(1, 0, 2)
        cross = np.cross(b-a, c-a)
        signed = cross @ normal
        if (abs(signed) < np.maximum(.007, .45*np.linalg.norm(cross, axis=1))).any():
            continue
        new[signed < 0] = new[signed < 0, ::-1]
        outer, new_keys, freq = edge_counts(new, len(v))
        inner = new_keys[freq == 2]
        pos = np.searchsorted(keys, inner).clip(max=len(keys)-1)
        border = set(zip(ring, np.roll(ring, -1)))
        if (np.any(freq > 2) or np.any(keys[pos] == inner) or border & used
                or set(map(tuple, outer[:, ::-1])) != border):
            continue
        used.update(border)
        result.append(Patch(ring, new, shape.area, radius, rms,
                            4*np.pi*shape.area/shape.length**2, normal, open_top))
    info['eligible'] = len(result)
    return result, info


def samples(tri, cell):
    """Sample near corners and inside long triangles so a large opening cannot pass on rim votes."""
    center = tri.mean(1, keepdims=True)
    pts = [center[:, 0], (.68*tri + .32*center).reshape(-1, 3)]
    # Subdivide only for evaluating support. Boundary vertices remain exactly as exported.
    while len(tri):
        length = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
        ids = np.flatnonzero(length.max(1) > 4*cell)
        if not len(ids):
            break
        corners = (length[ids].argmax(1)[:, None] + np.arange(3)) % 3
        a, b, c = tri[ids[:, None], corners].transpose(1, 0, 2)
        mid = (a+b)/2
        tri = np.concatenate([np.stack([a, mid, c], axis=1), np.stack([mid, b, c], axis=1)])
        pts.append(tri.mean(1))
    return np.vstack(pts)


def select_photos(v, holes, B, med, poses, training, depth, cell):
    """Require three frontal agreements at each sample and one common, unoccluded photo."""
    if not holes:
        return []
    groups = [samples(v[h.faces], cell) for h in holes]
    lengths = list(map(len, groups))
    starts = np.cumsum([0] + list(map(len, groups)))[:-1]
    world = np.vstack(groups) @ B + med
    norms = np.stack([h.normal for h in holes]) @ B
    min_angle = np.array([.04 if h.normal[2] >= .91 else .12 for h in holes])
    centers = np.stack([v[h.ring].mean(0) for h in holes]) @ B + med
    h, w = depth.shape[1:]
    votes = np.zeros(len(world), 'i')
    conflicts = np.zeros(len(world), 'i')
    score = np.zeros(len(holes))
    best = np.full(len(holes), -1, 'i')
    for i in training:
        pose = poses[i]
        T = np.asarray(pose['T'])
        eye = -T[:3, :3].T @ T[:3, 3]
        rays = eye - centers
        dist = np.maximum(1e-10, np.linalg.norm(rays, axis=1))
        angle = (rays*norms).sum(1)/dist
        xy, z = project(world, pose)
        xy *= .5
        inside = (z > 0) & (xy >= 1).all(1) & (xy < [w-1, h-1]).all(1)
        x, y = xy[inside].astype(int).T
        d = np.zeros_like(z)
        d[inside] = depth[i, y, x]
        valid = (d > 0) & np.isfinite(d)
        tol = np.maximum(2*cell, .032*z)
        error = abs(d-z)/tol
        agree = valid & (error <= 1)
        votes += agree & np.repeat(angle > min_angle, lengths)
        conflicts += valid & (d-z > 1.5*tol)
        visible = np.logical_and.reduceat(agree, starts) & (angle > min_angle)
        quality = angle * pose['K'][0][0] / (dist*(1 + np.maximum.reduceat(error, starts)))
        for j in np.flatnonzero(visible & (quality > score)):
            hole = holes[j]
            px, zz = project(v[hole.ring] @ B + med, pose)
            if (zz <= 0).any() or (px < 2).any() or (px >= [2*w-2, 2*h-2]).any():
                continue
            a, b, c = project(v[hole.faces] @ B + med, pose)[0].transpose(1, 0, 2)
            # No projected fold-overs or degenerate UVs after OBJ rounding.
            if (cross_z(b-a, c-a) >= -.018).any():
                continue
            best[j], score[j] = i, quality[j]
    minimum = np.minimum.reduceat(votes, starts)
    veto = np.logical_or.reduceat(conflicts > .25*votes, starts)
    rows = []
    for j, hole in enumerate(holes):
        ok = minimum[j] >= (5 if hole.open_top else 3) and not veto[j] and best[j] >= 0
        rows.append(dict(id=int(hole.ring.min()), area_cells=round(hole.area, 2),
                         open_top=hole.open_top,
                         normal=hole.normal.round(4).tolist(), min_votes=int(minimum[j]),
                         conflict=bool(veto[j]), photo=int(best[j]) if ok else None))
    return rows


def screen_visibility(v, faces, holes, rows, B, med, poses, training, depth, cell):
    """Veto overwrite in any input camera. Only training images contribute depth evidence."""
    which = [i for i, row in enumerate(rows) if row['photo'] is not None]
    if not which:
        return
    o = o3()
    vertices = o.core.Tensor(v.astype('f'))
    original = o.t.geometry.RaycastingScene()
    original.add_triangles(vertices, o.core.Tensor(faces.astype('uint32')))
    added = o.t.geometry.RaycastingScene()
    patch_faces = [holes[i].faces for i in which]
    added.add_triangles(vertices, o.core.Tensor(np.vstack(patch_faces).astype('uint32')))
    ids = np.repeat(np.arange(len(which)), list(map(len, patch_faces)))
    totals = np.zeros((len(which), 5), dtype=np.int64)
    h, w = depth.shape[1:]
    y, x = np.indices((h, w), dtype='f')
    rays = np.empty((h, w, 6), 'f')
    train = set(training)
    for i, pose in enumerate(poses):
        K, T = np.asarray(pose['K']), np.asarray(pose['T'])
        R, t = T[:3, :3], T[:3, 3]
        rays[:, :, :3] = (-R.T@t-med) @ B.T
        rays[:, :, 3] = (2*x+.5-K[0, 2])/K[0, 0]
        rays[:, :, 4] = (2*y+.5-K[1, 2])/K[1, 1]
        rays[:, :, 5] = 1
        rays[:, :, 3:] = rays[:, :, 3:] @ (R @ B.T).astype('f')
        hits = added.cast_rays(o.core.Tensor.from_numpy(rays))
        z = hits['t_hit'].numpy()
        hit = np.isfinite(z)
        if not hit.any():
            continue
        old = original.cast_rays(o.core.Tensor(rays[hit]))['t_hit'].numpy()
        visible = z[hit] < old
        idx = ids[hits['primitive_ids'].numpy()[hit][visible]]
        replaced = np.isfinite(old[visible])
        totals[:, 1] += np.bincount(idx[replaced], minlength=len(which))
        if i not in train:
            continue
        d = depth[i][hit][visible].astype('f')
        dz = d - z[hit][visible]
        known = np.isfinite(d) & (d > 0)
        tol = np.maximum(2*cell, .032*z[hit][visible])
        tests = [np.ones_like(known), known, known & (abs(dz) <= tol), known & (dz > 1.5*tol)]
        for k, test in zip((0, 2, 3, 4), tests):
            totals[:, k] += np.bincount(idx[test], minlength=len(which))
    for i, values in zip(which, totals):
        changed, replaced, known, agree, conflict = map(int, values)
        rows[i].update(training_pixels=changed, replaced=replaced, known=known,
                       agreement=agree, conflicts=conflict)
        # Match the final coverage and agreement thresholds per patch. Do not train
        # a patch to overwrite an existing textured pixel, even if its depth is plausible.
        if (not changed or replaced or known < .8*changed
                or agree < .90*known or conflict > .002*known):
            rows[i]['photo'] = None


def photo_atlas(writer, job, v, patches, B, med, poses, depth):
    """Pack actual image crops, retaining surrounding pixels as texture gutters."""
    size, pad = 4096, 8
    canvas = np.zeros((size, size, 3), 'uint8')
    parts = []
    x = y = row = index = 0
    cached = None

    def flush():
        name = f'patch_{index}'
        tile = canvas[:y+row, :max_width]
        writer.texture(name, tile)
        vs, fs, ns, uv = map(np.vstack, zip(*parts))
        writer.add('photo_patch', name, vs, fs, ns, uv / tile.shape[1::-1])

    offset = max_width = 0
    for hole, i in sorted(patches, key=lambda p: p[1]):
        pose = poses[i]
        if i != cached:
            image = read(job / 'images' / pose['name'])
            if image.shape[:2] != tuple(2*s for s in depth.shape[1:]):
                raise ValueError('Photo and half-resolution depth mismatch')
            cached = i
        ids, local = np.unique(hole.faces, return_inverse=True)
        pts = v[ids]
        uv, _ = project(pts @ B + med, pose)
        low = np.maximum(0, np.floor(uv.min(0)).astype(int) - pad)
        high = np.minimum(image.shape[1::-1], np.ceil(uv.max(0)).astype(int) + pad)
        w, h = high-low
        if max(w, h) > size:
            raise ValueError('Photo patch exceeds atlas size')
        wrap = x + w > size
        if y + (row if wrap else 0) + h > size:
            flush()
            canvas.fill(0)
            x = y = row = offset = max_width = 0
            index += 1
            parts.clear()
        elif wrap:
            x, y, row = 0, y+row, 0
        canvas[y:y+h, x:x+w] = image[low[1]:high[1], low[0]:high[0]]
        parts.append((pts, local.reshape(-1, 3)+offset, np.broadcast_to(hole.normal, pts.shape),
                      uv - low + [x, y]))
        offset += len(pts)
        x, row = x+w, max(h, row)
        max_width = max(max_width, x)
    if parts:
        flush()
