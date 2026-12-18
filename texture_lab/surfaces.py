"""Bounded, upward-facing holes in a Z-up bridge export. No changes to existing faces."""
from collections import Counter
from dataclasses import dataclass
import numpy as np
import shapely as shp
from scipy.spatial import cKDTree


@dataclass
class Hole:
    ring: np.ndarray
    faces: np.ndarray
    area: float
    span: float
    rms: float
    compactness: float
    normal: np.ndarray


def edge_counts(faces, n):
    e = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    key = e.min(1).astype('int64') * n + e.max(1)
    keys, first, count = np.unique(key, return_index=True, return_counts=True)
    return e[first[count == 1]], keys, count


def cross_z(x, y):
    return x[..., 0]*y[..., 1] - x[..., 1]*y[..., 0]


def candidates(v, f, normals, cell):
    """Find cycles even when two holes touch at a branching boundary vertex."""
    if not hasattr(shp, 'constrained_delaunay_triangles'):
        raise RuntimeError('Requires Shapely 2.1+ with GEOS 3.10+')
    edge, keys, counts = edge_counts(f, len(v))
    directed = set(map(tuple, edge))
    used = set()
    reject = Counter()
    info = dict(boundary_edges=len(edge), nonmanifold_edges=int(np.sum(counts > 2)))
    # Keep a one-to-one map back to the source vertices after XY polygonization.
    flat = v[:, :2] / cell
    lookup = {}
    for i in np.unique(edge):
        key = tuple(flat[i])
        lookup[key] = int(i) if key not in lookup else -1
    polygons = shp.get_parts(shp.polygonize(shp.linestrings(flat[edge])))
    centers = v[f].mean(1) / cell
    tree = cKDTree(centers[:, :2])
    results = []
    for poly in sorted(polygons, key=lambda p: p.area, reverse=True):
        if not 3 <= poly.area <= 4000 or not poly.is_valid:
            reject['area_or_shape'] += 1
            continue
        ring = np.array([lookup[tuple(t)] for t in list(poly.exterior.coords)[:-1]])
        if ring.min() < 0 or len(ring) > 240 or len(np.unique(ring)) != len(ring):
            reject['ambiguous_boundary'] += 1
            continue
        # Clockwise boundary on the original surface, counterclockwise new triangles.
        if shp.is_ccw(poly.exterior):
            ring = ring[::-1]
        border = set(zip(ring, np.roll(ring, -1)))
        if not border.issubset(directed) or border & used:
            reject['open_or_inconsistent'] += 1
            continue
        pts = v[ring] / cell
        origin = pts.mean(0)
        radius = np.linalg.norm(pts-origin, axis=1).max()
        if radius > 85 or normals[ring, 2].mean() < .54:
            reject['span_or_orientation'] += 1
            continue
        _, s, axes = np.linalg.svd(pts-origin, full_matrices=False)
        normal = axes[2] * np.sign(axes[2, 2])
        rms = s[2] / np.sqrt(len(ring))
        if normal[2] < .91 or rms > .97 or np.max(abs((pts-origin) @ normal)) > 3.2:
            reject['nonplanar'] += 1
            continue
        shape = shp.Polygon(flat[ring])
        near = tree.query_ball_point(origin[:2], radius+1)
        local = centers[near]
        inside = shp.contains_xy(shape, local[:, 0], local[:, 1])
        if np.any(inside & (abs((local-origin) @ normal) < 1.5)):
            reject['existing_surface'] += 1
            continue
        tris = shp.get_parts(shp.constrained_delaunay_triangles(shape))
        faces = np.array([[lookup[tuple(t)] for t in list(tri.exterior.coords)[:3]] for tri in tris])
        if len(faces) != len(ring)-2:
            reject['incomplete'] += 1
            continue
        a, b, c = (v[faces]/cell).transpose(1, 0, 2)
        cross = np.cross(b-a, c-a)
        if np.any(abs(cross[:, 2]) < .007):
            reject['sliver'] += 1
            continue
        flip = cross[:, 2] < 0
        faces[flip] = faces[flip, ::-1]
        outer, new_keys, nc = edge_counts(faces, len(v))
        inner = new_keys[nc == 2]
        pos = np.searchsorted(keys, inner).clip(max=len(keys)-1)
        if (set(map(tuple, outer[:, ::-1])) != border or np.any(nc > 2)
                or np.any(keys[pos] == inner)):
            reject['topology'] += 1
            continue
        used.update(border)
        compactness = 4*np.pi*shape.area / shape.length**2
        results.append(Hole(ring, faces, shape.area, radius, rms, compactness, normal))
    info.update(cycles=len(polygons), eligible=len(results), excluded=dict(reject))
    return results, info


def supports(points, poses, good, depth, cell, up):
    """Count observations from above, conflicts and occlusions at each point."""
    result = np.zeros((len(points), 3), 'i')
    h, w = depth.shape[1:]
    for i in good:
        cam = poses[i]
        T, K = np.array(cam['T']), np.array(cam['K'])
        p = points @ T[:3, :3].T + T[:3, 3]
        z = p[:, 2]
        xy = p[:, :2] / np.maximum(z[:, None], 1e-6)
        px = (xy * K[[0, 1], [0, 1]] + K[:2, 2] + .5) / 2
        valid = (z > 0) & (px > 1).all(1) & (px < [w-1, h-1]).all(1)
        ids = np.flatnonzero(valid)
        x, y = px[ids].astype(int).T
        d = depth[i, y, x].astype('f')
        dz = d-z[ids]
        tol = np.maximum(cell * 2., .032 * z[ids])
        above = -(p[ids] @ (T[:3, :3] @ up)) > .04 * z[ids]
        result[ids, 0] += (d > 0) & (abs(dz) <= tol) & above
        result[ids, 1] += (d > 0) & (dz > 1.5*tol)
        result[ids, 2] += (d > 0) & (dz < -tol)
    return result


def evidence(v, holes, B, med, poses, good, depth, cell):
    if not holes:
        return []
    f = np.concatenate([h.faces for h in holes])
    tri = v[f]
    center = tri.mean(1, keepdims=True)
    samples = np.concatenate([center, .68*tri+.32*center], axis=1)
    votes = supports(samples.reshape(-1, 3) @ B + med, poses, good, depth, cell, B[2])
    result = []
    for h, vote in zip(holes, np.split(votes, np.cumsum([len(h.faces)*4 for h in holes])[:-1])):
        a, b, c = v[h.faces].transpose(1, 0, 2)
        weights = np.repeat(abs(cross_z(b-a, c-a)), 4)
        valid, conflict, hidden = vote.T
        supported = (valid >= 3) & (conflict <= valid*.25)
        veto = (conflict >= 2) & (conflict > valid*.25)
        coverage = np.average(supported, weights=weights)
        disagreement = np.average(veto, weights=weights)
        result.append(dict(id=int(h.ring.min()), edges=len(h.ring), area_cells=round(h.area, 2),
                           verified=bool(supported.all() and not veto.any() and h.rms <= .5),
                           rms_cells=round(h.rms, 3), compactness=round(h.compactness, 3),
                           supported_fraction=round(float(coverage), 4),
                           conflict_fraction=round(float(disagreement), 4),
                           median_votes=np.median(vote, axis=0).tolist()))
    return result
