"""Filter small isolated bridge mesh components, keeping the original material charts."""
import shutil

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from retouch import Writer, parse, project


def depth_votes(points, poses, views, depth, cell):
    """A closer measured surface occludes the sample. Only a farther one contradicts it."""
    h, w = depth.shape[1:]
    votes = np.zeros((len(points), 2), dtype=np.int32)
    for i in views:
        xy, z = project(points, poses[i])
        xy *= .5
        ids = np.flatnonzero((z > 0) & (xy >= 1).all(1) & (xy < [w-1, h-1]).all(1))
        x, y = xy[ids].astype(int).T
        d = depth[i, y, x].astype(float)
        valid = (d > 0) & np.isfinite(d)
        tol = np.maximum(2*cell, .032*z[ids])
        votes[ids, 0] += valid & (abs(d - z[ids]) <= tol)
        votes[ids, 1] += valid & (d - z[ids] > 1.5*tol)
    return votes


def filter_islands(v, faces, cell, B, med, poses, views, depth, *, conflicts_only=False):
    """Measure each disconnected island in voxel units, independent of UV/normal splits."""
    xyz, weld = np.unique(v, axis=0, return_inverse=True)
    f = weld.ravel()[faces]
    graph = coo_matrix((np.ones(f.size, 'b'), (f.ravel(), np.roll(f, 1, axis=1).ravel())),
                       shape=(len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    ids = labels[f[:, 0]]
    a, b, c = xyz[f].transpose(1, 0, 2)
    weights = np.linalg.norm(np.cross(b-a, c-a), axis=1) / (2*cell**2)
    area = np.bincount(ids, weights=weights, minlength=count)
    sizes = np.bincount(ids, minlength=count)
    high = np.full((count, 3), -np.inf)
    low = -high
    np.maximum.at(high, labels, xyz)
    np.minimum.at(low, labels, xyz)
    span = np.linalg.norm(high-low, axis=1)/cell
    # Preserve large and elongated structures, plus anything attached at even one vertex.
    anchor = (area >= 240) | (span >= 36)
    anchor[area.argmax()] = True
    gap = np.full(count, np.inf)
    tree = cKDTree(xyz[anchor[labels]])
    np.minimum.at(gap, labels, tree.query(xyz)[0]/cell)
    small = (~anchor & (gap > 4) & (area > 0) & (area <= 160) & (span <= 28)
             & ((span <= 10) | (area >= .045*span**2)))
    sel = np.flatnonzero(small[ids])
    # Use all available depths as a veto against deleting real, small scene details.
    tri = xyz[f[sel]]
    center = tri.mean(1, keepdims=True)
    samples = np.concatenate([center, .68*tri + .32*center], axis=1)
    votes = depth_votes(samples.reshape(-1, 3) @ B + med, poses, views, depth, cell)
    support, conflict = votes.T

    def fraction(mask):
        return np.bincount(ids[sel], weights=weights[sel]*mask.reshape(-1, 4).mean(1),
                           minlength=count) / np.maximum(area, 1e-12)

    stable = fraction(support >= 3)
    disputed = fraction((conflict >= 3) & (conflict > 2*support))
    weak = fraction((support >= 1) & (support <= 2))
    # Unknown/occluded samples do not count as positive reasons to remove an island.
    remote = (gap > 12) & (area <= 90) & (span <= 22) & (weak >= .8)
    if conflicts_only:
        remote[:] = False
    remove = small & (stable < .15) & ((disputed >= .65) | remote)
    lost = float(area[remove].sum()/area.sum())
    blocked = lost > .01 or sizes[remove].sum() > len(f)*.03
    report = dict(components=int((sizes > 0).sum()), candidates=int(small.sum()),
                  conflicts_only=conflicts_only,
                  blocked_by_budget=bool(blocked), proposed_area_fraction=lost,
                  proposed=[dict(component=int(j), faces=int(sizes[j]), area_cells=round(area[j], 2),
                                 span_cells=round(span[j], 2), gap_cells=round(gap[j], 2),
                                 stable_fraction=round(stable[j], 4),
                                 reason='conflict' if disputed[j] >= .65 else 'remote_weak')
                            for j in np.flatnonzero(remove)])
    if blocked:
        remove[:] = False
    report.update(removed_components=int(remove.sum()), removed_faces=int(sizes[remove].sum()))
    return ~remove[ids], report


class SubsetWriter(Writer):
    """Reuse the bridge index writer with existing material and texture files."""
    def __init__(self, obj):
        self.obj = obj
        self.offset, self.nf, self.maps, self.parts = 1, 0, set(), []
        obj.write('# Wavefront OBJ | cleaned bridge mesh\nmtllib roof.mtl\n')


def write_subset(base, target, loaded, keep):
    """Compact indices, dropping unused vertices and whole unused materials, without rebaking."""
    v, n, inv, uv, groups = loaded
    target.mkdir(parents=True)
    # Bridge Writer emits a single map_Kd block per material, with the same name as the PNG.
    blocks = (base / 'roof.mtl').read_text(encoding='ascii').split('newmtl ')[1:]
    materials = {block.splitlines()[0].strip(): 'newmtl ' + block for block in blocks}
    pos = 0
    with (target / 'roof.obj').open('w', encoding='ascii', newline='\n') as obj, \
            (target / 'roof.mtl').open('w', encoding='ascii', newline='\n') as mtl:
        writer = SubsetWriter(obj)
        for name, indices in groups.items():
            use = indices[keep[pos:pos+len(indices)]]
            pos += len(indices)
            if not len(use):
                continue
            if f'map_Kd {name}.png' not in materials[name].splitlines():
                raise ValueError('Unexpected texture mapping')
            shutil.copyfile(base / (name+'.png'), target / (name+'.png'))
            mtl.write(materials[name].rstrip() + '\n\n')
            writer.maps.add(name)
            verts, local = np.unique(use, return_inverse=True)
            kind = 'scene' if name.startswith('photos') else 'video'
            writer.add(kind, name, v[inv[verts]], local.reshape(-1, 3), n[inv[verts]], uv[verts])
    check = parse(target)
    if pos != len(keep) or check['triangles'] != keep.sum():
        raise ValueError('Unexpected face count after component cleanup')
