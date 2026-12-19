"""Appearance-only repair for the identified rooftop OBJ export, without a depth cache."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import shapely as shp

from check_geometry import Layer
from compare import Model
from islands import write_subset
from repair import PatchWriter
from retouch import load_model, o3, parse
from surfaces import cross_z, edge_counts

# This local frame, the confirmed wall envelope and the donor bays belong to one survey only.
# Reject other scenes rather than extrapolating rooftop geometry to unrelated jobs.
FRAME = np.array([[.981511539, .190458845, -.018987547],
                  [-.191401152, .977093723, -.093023951],
                  [.000835378561, .0949383195, .995482806]])
# Horizontal limits of each damaged bay and an intact reference strip in the same fence.
BAYS = [
    (-2.84, -2.625, -2.881, -2.821),
    (-2.51, -2.34, -2.548, -2.501),
    (-2.22, -2.06, -2.32, -2.20),
    (-1.49, -1.23, -1.717, -1.534),
    (-1.15, -.90, -1.746, -1.509),
    (-.90, -.55, -1.746, -1.509),
    (-.55, -.193, -.534, -.365),
    (-.08, .068, .100, .213),
    (1.38, 1.47, 1.481, 1.551),
    (1.89, 2.05, 2.030, 2.104),
    (2.14, 2.35, 2.342, 2.455),
    (2.46, 2.65, 2.653, 2.768),
    (2.76, 2.93, 2.645, 2.764),
]


def keep_components(v, f):
    """Retain large components, close details and the continuous surface."""
    pts, inv = np.unique(v, axis=0, return_inverse=True)
    triangles = inv.ravel()[f]
    graph = coo_matrix((np.ones(f.size, 'b'), (triangles.ravel(),
                        np.roll(triangles, 1, axis=1).ravel())), shape=(len(pts),)*2)
    count, label = connected_components(graph, directed=False)
    ids = label[triangles[:, 0]]
    a, b, c = pts[triangles].transpose(1, 0, 2)
    area = np.bincount(ids, weights=np.linalg.norm(np.cross(b-a, c-a), axis=1)/2)
    sizes = np.bincount(ids)
    anchor = area >= .012
    gap = np.full(count, np.inf)
    np.minimum.at(gap, label, cKDTree(pts[anchor[label]]).query(pts)[0])
    drop = (~anchor & ((gap > .045) | ((sizes < 50) & (gap > .014))))
    if area[drop].sum() > .02*area.sum() or sizes[drop].sum() > .04*len(f):
        raise ValueError('Unexpected removal budget for this export')
    info = dict(components=count, removed_faces=int(sizes[drop].sum()),
                removed_area_fraction=float(area[drop].sum()/area.sum()),
                removed_components=int(drop.sum()), removed_ids=np.flatnonzero(drop).tolist())
    # Bright background sheets continue the short return walls far above their top rails.
    x, y, z = (v[f].mean(1) @ FRAME.T).T
    sky = (x < .64) & (((y < -3.06) & (z > .584)) | ((y > 2.91) & (z > .595)))
    info['background_faces'] = int((sky & ~drop[ids]).sum())
    return ~(drop[ids] | sky), info


def wall_mask(p):
    return np.abs(p[:, 0]+.539+.013*p[:, 1]) < .071


def slat_depth(y, z):
    return np.interp(y, [-3, -2.45, -1, 0, 1, 2, 3],
                     [-.502, -.512, -.525, -.542, -.559, -.572, -.58]) + .016*z


def gaps(points, faces):
    """Subtract the projected original triangles. Clip to the visible extent of the slats."""
    keep = wall_mask(points)[faces].all(1)
    # No snap rounding here. Exact edge coordinates let us lift boundary vertices
    # back onto the original 3D rim, including the small depth steps at the posts.
    polys = shp.polygons(points[faces[keep], 1:])
    occupied = shp.union_all(polys[shp.area(polys) > 1e-12])
    envelope = shp.Polygon([(-3.064, -.268), (0., -.269), (2.94, -.248),
                            (2.94, .562), (-3.064, .557)])
    remnants = []
    for poly in sorted(shp.get_parts(envelope.difference(occupied)), key=lambda p: -p.area):
        if poly.area < .00020:
            break
        lo, bottom, hi, top = poly.bounds
        bay = next((b for b in BAYS if b[0] < (lo+hi)/2 < b[1]), None)
        if bay is None or hi-lo > .33:
            continue
        if -.27 < poly.centroid.x < .05 and top > -.05:
            continue  # do not bridge the central gate or handle
        remnants.append((poly, bay))

    # Raised posts project in front of the slats. Continue the infill underneath
    # them instead of stretching horizontal texture rows up the sides of the posts.
    dx = points[:, 0] - slat_depth(points[:, 1], points[:, 2])
    slats = ((dx > -.02) & (dx < .012))[faces].all(1)
    polys = shp.polygons(points[faces[slats], 1:])
    occupied = shp.union_all(polys[shp.area(polys) > 1e-12])
    for bay in BAYS:
        seeds = [p for p, ref in remnants if ref == bay]
        if not seeds:
            continue
        low = min(p.bounds[1] for p in seeds)-.014
        high = max(p.bounds[3] for p in seeds)+.014
        roi = shp.box(bay[0], low, bay[1], high).intersection(envelope)
        for poly in shp.get_parts(roi.difference(occupied)):
            if poly.area > .00018 and any(poly.intersects(p) for p in seeds):
                yield poly, bay


def refine(xy, faces):
    """Bisect long interior edges, keeping the boundary coordinates and connectivity."""
    initial = len(xy)
    for _ in range(2):
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
        pairs, counts = np.unique(edges.reshape(-1, 2), axis=0, return_counts=True)
        length = np.linalg.norm(xy[pairs[:, 0]]-xy[pairs[:, 1]], axis=1)
        cut = (length > .040) & (counts == 2)
        if not cut.any():
            break
        # Split each shared edge on both incident faces, even if a face has multiple splits.
        split = {tuple(pair): i+len(xy) for i, pair in enumerate(pairs[cut])}
        xy = np.vstack([xy, xy[pairs[cut]].mean(1)])
        pending = faces.tolist()
        out = []
        while pending:
            a, b, c = pending.pop()
            for _ in range(3):
                mid = split.get((min(a, b), max(a, b)))
                if mid is not None:
                    pending.extend([[a, mid, c], [mid, b, c]])
                    break
                a, b, c = b, c, a
            else:
                out.append([a, b, c])
        faces = np.array(out)
    return xy, faces, initial


def patch_mesh(poly, pts, tree):
    """Lift a constrained triangulation to the measured edges of a missing slat region."""
    pieces = shp.get_parts(shp.constrained_delaunay_triangles(poly))
    xy, inv = np.unique(shp.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3].reshape(-1, 2),
                        axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    a, b, c = xy[faces].transpose(1, 0, 2)
    signed = cross_z(b-a, c-a)
    faces[signed < 0] = faces[signed < 0, ::-1]
    faces = faces[abs(signed) > 1e-9]
    xy, faces, initial = refine(xy, faces)
    dist, ids = tree.query(xy)
    xyz = pts[ids].copy()
    local = xyz @ FRAME.T
    local[:, 1:] = xy
    slat = slat_depth(xy[:, 0], xy[:, 1])
    # Decouple the slat depth from the raised posts. Avoid a sloping or folded infill.
    offset = (dist > .006) | (abs(local[:, 0]-slat) > .013)
    local[offset, 0] = slat[offset]
    local[initial:, 0] = slat[initial:]
    free = (dist > 1e-7) | offset | (np.arange(len(xy)) >= initial)
    xyz[free] = local[free] @ FRAME
    return xyz, faces, xy


def wall_texture(scene, bay, scale=1400):
    """Ray-sample the intact, textured louvres in wall coordinates, keeping the original row pitch."""
    o = o3()
    width = round((bay[3]-bay[2])*scale)
    height = round(.86*scale)
    y, x = np.indices((height, width), dtype='f')
    origin = np.stack([np.full_like(x, -.32), bay[2]+(x+.5)/scale, .58-(y+.5)/scale], axis=2)
    ray = np.broadcast_to(-FRAME[0], origin.shape)
    hit = np.isfinite(scene.cast(o.core.Tensor(np.concatenate([origin @ FRAME, ray], axis=2).astype('f'))))
    image = np.empty((height, width, 3), 'uint8')
    image[hit] = scene.color(hit)
    if not hit.all():
        from scipy.ndimage import distance_transform_edt
        nearest = distance_transform_edt(~hit, return_distances=False, return_indices=True)
        image[~hit] = image[tuple(nearest[:, ~hit])]
    return image, float(hit.mean())


def sill(bay, start, width):
    """Return the lower rim to the underside of the floor at missing wall/floor junctions."""
    lo, hi = bay[:2]
    y = np.linspace(lo, hi, 14)
    z = np.interp(y, [-3.064, 0., 2.94], [-.268, -.269, -.248])
    x = slat_depth(y, z)
    upper = np.column_stack([x, y, z+.0005])
    bottom = np.column_stack([x, y, z-.028])
    inner = bottom.copy()
    inner[:, 0] += .116
    pts = np.vstack([upper, bottom, inner])
    i = np.delete(np.arange(27), 13)
    faces = np.vstack([np.column_stack([i, i+14, i+1]), np.column_stack([i+1, i+14, i+15])])
    uv = np.column_stack([np.tile(np.linspace(.05, .95, 14)*width+start, 3),
                          np.repeat([.973, .984, .998], 14)])
    return pts @ FRAME, faces, uv


def offset_folds(model, v, f):
    """Keep infill behind folded silhouettes which already have two incident triangles."""
    points, inv = np.unique(np.vstack([model.v, v.round(8)]), axis=0, return_inverse=True)
    src, dst = np.split(inv.ravel(), [len(model.v)])
    _, keys, counts = edge_counts(src[model.faces], len(points))
    _, new, freq = edge_counts(dst[f], len(points))
    pos = np.searchsorted(keys, new).clip(max=len(keys)-1)
    conflict = new[(keys[pos] == new) & (counts[pos]+freq > 2)]
    if len(conflict):
        ids = np.union1d(conflict // len(points), conflict % len(points))
        v[np.isin(dst, ids)] -= .0006*FRAME[0]


def bake_wall(target, model, groups, offset, regions):
    writer = PatchWriter(target, offset, groups, 'estimated_louvres')
    parts, rows = [], []
    exposed, _, _ = edge_counts(model.faces, len(model.v))
    wall = model.v[np.unique(exposed)]
    wall = wall[wall_mask(wall @ FRAME.T)]
    tree = cKDTree((wall @ FRAME.T)[:, 1:])
    scene = Layer(o3(), model, wall_mask(model.v @ FRAME.T)[model.faces].all(1))
    start = 0
    tiles = []
    sills = set()
    try:
        for bay in BAYS:
            selected = [p for p, ref in regions if ref == bay]
            if not selected:
                continue
            tile, coverage = wall_texture(scene, bay)
            if coverage < .92:
                raise ValueError(f'Incomplete reference strip at {bay}: {coverage}')
            low = min(p.bounds[0] for p in selected)
            high = max(p.bounds[2] for p in selected)
            for poly in selected:
                xyz, f, xy = patch_mesh(poly, wall, tree)
                u = .03 + .94*(xy[:, 0]-low)/(high-low)
                if bay[0] in (-2.84, -2.51, -2.22, 2.46, 2.79):
                    u = 1-u
                uv = np.stack([u*tile.shape[1] + start, (.58-xy[:, 1])/.86], axis=1)
                parts.append((xyz, f, uv))
                rows.append(dict(bounds=poly.bounds, area=poly.area, donor=bay[2:],
                                 donor_coverage=coverage, triangles=len(f)))
            if min(p.bounds[1] for p in selected) < -.259 and bay[0] < 0:
                sills.add(len(parts))
                parts.append(sill(bay, start, tile.shape[1]))
            start += tile.shape[1]
            tiles.append(tile)
        canvas = np.hstack(tiles)
        pos = np.cumsum([0]+[len(part[0]) for part in parts])
        normals = np.tile(FRAME[0], (pos[-1], 1))
        for i in sills:
            normals[pos[i]+14:pos[i]+28] = (FRAME[0]+FRAME[2])/np.sqrt(2)
            normals[pos[i]+28:pos[i+1]] = FRAME[2]
        v = np.vstack([p[0] for p in parts])
        f = np.vstack([part[1]+i for part, i in zip(parts, pos)])
        offset_folds(model, v, f)
        uv = np.vstack([p[2] for p in parts])
        uv[:, 0] /= start
        writer.texture('louvres', canvas)
        writer.add('wall', 'louvres', v, f, normals, uv)
    finally:
        writer.close()
    return rows


def view(model, center, eye, extent, width=1280, height=800, perspective=False):
    """Re-render a fixed view in the wall frame with the exported UVs and materials."""
    o = o3()
    front = -np.array(eye, float)
    distance = np.linalg.norm(front)
    front /= distance
    right = np.cross(front, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, front)
    y, x = np.indices((height, width), dtype='f')
    offset = (((x+.5-width/2)*extent/width)[:, :, None]*right
              - ((y+.5-height/2)*extent/width)[:, :, None]*up)
    position = np.array(center) - distance*front
    if perspective:
        origins = np.broadcast_to(position, offset.shape)
        dirs = distance*front+offset
    else:
        origins = position+offset
        dirs = np.broadcast_to(front, offset.shape)
    rays = o.core.Tensor(np.concatenate([origins @ FRAME, dirs @ FRAME], axis=2).astype('f'))
    valid = np.isfinite(model.cast(rays))
    image = np.full((height, width, 3), 135, 'uint8')
    image[valid] = model.color(valid)
    return image


def previews(model):
    layer = Layer(o3(), model, np.ones(len(model.faces), bool))
    return [
        view(layer, [0, -1.93, .08], [2, -2.4, 3.2], 3.24),
        view(layer, [-.49, -1.20, -.045], [.80, -.51, .51], 1.31, perspective=True),
        view(layer, [0, 0, .18], [-4., -2.6, 2.6], 6.83),
        view(layer, [-.45, -2.52, .14], [1.6, -.89, .65], 1.55),
    ]


def topology(model, mask):
    v, inv = np.unique(model.v, axis=0, return_inverse=True)
    boundary, _, counts = edge_counts(inv.ravel()[model.faces[mask]], len(v))
    return dict(boundary=len(boundary), nonmanifold=int((counts > 2).sum()))


def run(source, output):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError('Choose a new output directory outside the source Model')
    with (source/'roof.obj').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != 'f4b90c3065b021fcbc6c63e230503b0eb2e7fcfa4468d9aca867333778bfee60':
        raise ValueError('This measured profile is specific to the supplied rooftop OBJ')
    output.mkdir(parents=True)
    target = output / 'Model'
    original = Model(source)
    before = previews(original)
    initial = topology(original, np.ones(len(original.faces), bool))
    del original
    loaded = load_model(source)
    v, _, inv, _, groups = loaded
    f = inv[np.vstack(list(groups.values()))]
    keep, stats = keep_components(v, f)
    regions = list(gaps(v@FRAME.T, f[keep]))
    write_subset(source, target, loaded, keep)
    cleaned = Model(target)
    baseline = topology(cleaned, np.ones(len(cleaned.faces), bool))
    _, _, _, uv, groups = load_model(target)
    patches = bake_wall(target, cleaned, groups, len(uv), regions)
    del cleaned
    validation = parse(target)
    final = Model(target)
    checks = topology(final, np.ones(len(final.faces), bool))
    if checks['nonmanifold'] > baseline['nonmanifold']:
        raise ValueError('New non-manifold edges detected in the output')
    for name in groups:
        with (source/(name+'.png')).open('rb') as src, (target/(name+'.png')).open('rb') as dst:
            if hashlib.file_digest(src, 'sha256').digest() != hashlib.file_digest(dst, 'sha256').digest():
                raise ValueError('Original texture changed')
    after = previews(final)
    for i, (left, right) in enumerate(zip(before, after), 1):
        compare = np.hstack([left, np.full((len(left), 8, 3), 245, 'uint8'), right])
        cv.imencode('.png', compare)[1].tofile(str(output/f'view_{i}.png'))
    report = dict(source_sha256=digest, depth_verified=False, original_faces=len(f),
                  output_faces=validation['triangles'], removed=stats, original=initial,
                  after_cleanup=baseline, final=checks, original_textures_preserved=True,
                  maps=len(validation['maps']), infill_regions=len(patches),
                  added_faces=validation['triangles']-int(keep.sum()), estimated_patches=patches)
    (output/'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    archive = output/'roof_repaired.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for path in sorted(target.iterdir()):
            z.write(path, 'Model/'+path.name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Archive CRC check failed')
    print(archive, report['infill_regions'], 'regions,', report['output_faces'], 'faces')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Unpacked Model directory from the rooftop export')
    parser.add_argument('output', type=Path, help='New output directory')
    args = parser.parse_args()
    run(args.source, args.output)
