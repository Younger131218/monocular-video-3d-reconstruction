"""Create an independent, review-only bridge mesh candidate with fewer islands and textured holes."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

if __name__ == '__main__' and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_geometry import compare
from islands import filter_islands, write_subset
from local_patches import photo_atlas, planar_holes, screen_visibility, select_photos
from repair import PatchWriter, holdout, load_job
from retouch import load_model, parse, read
from surfaces import edge_counts
from bridge.postprocess import accept_geometry


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def export_patches(job, base, out, loaded, B, med, poses, training, depth, cell, top_gaps):
    v, n, inv, uv, groups = loaded
    f = inv[np.vstack(list(groups.values()))]
    holes, report = planar_holes(v, f, n, cell, top_gaps)
    rows = select_photos(v, holes, B, med, poses, training, depth, cell)
    screen_visibility(v, f, holes, rows, B, med, poses, training, depth, cell)
    chosen = [(hole, row['photo']) for hole, row in zip(holes, rows) if row['photo'] is not None]
    out.mkdir()
    save(out / 'holes.json', rows)
    report.update(original_faces=len(f), estimated_id=None, training_views=len(training),
                  supported_holes=len(chosen),
                  wall_holes=sum(int(abs(h.normal[2]) <= .45) for h, _ in chosen),
                  top_gaps=sum(h.open_top for h, _ in chosen),
                  edges_closed=sum(h.edges_closed for h, _ in chosen))
    if chosen:
        joined = np.vstack([f]+[h.faces for h, _ in chosen])
        boundary, _, counts = edge_counts(joined, len(v))
        if (len(boundary) != report['boundary_edges']-report['edges_closed']
                or int((counts > 2).sum()) != report['nonmanifold_edges']):
            raise ValueError('Patches overlap or introduce non-manifold edges')
        target = out / 'Model'
        target.mkdir()
        for name in ['roof.obj', 'roof.mtl'] + [k+'.png' for k in groups]:
            shutil.copyfile(base / name, target / name)
        writer = PatchWriter(target, len(uv), groups, 'photo_patch')
        try:
            photo_atlas(writer, job, v, chosen, B, med, poses, depth)
        finally:
            writer.close()
        if parse(target)['triangles'] != len(joined):
            raise ValueError('Unexpected number of faces after patching')
        report.update(output_faces=len(joined), added_faces=writer.nf, atlases=list(writer.alias.values()))
    save(out / 'geometry.json', report)
    return report


def run(job, out, model=None, *, clean=True, conflicts_only=False, repair=True,
        top_gaps=False, preview=()):
    start = time.perf_counter()
    job = job.resolve(strict=True)
    base = (model or job / 'baked/00_0/Model').resolve(strict=True)
    out = out.resolve()
    if out.is_relative_to(job) or out.is_relative_to(base):
        raise ValueError('Output must be outside the source job and model')
    if not (clean or repair):
        raise ValueError('Enable cleanup or patching')
    out.mkdir(parents=True, exist_ok=False)
    result = dict(status='incomplete', choice='original')
    save(out / 'decision.json', result)
    poses, good, B, med, cell, mesh, _, depth = load_job(job)
    if (depth.ndim != 3 or len(np.unique(good)) != len(good) or len(good) < 3
            or np.any(good < 0) or np.any(good >= len(poses))):
        raise ValueError('Invalid depth views')
    frame = read(job / 'images' / poses[good[0]]['name'])
    if frame.shape[:2] != tuple(2*s for s in depth.shape[1:]):
        raise ValueError('Expected half-resolution depth in a bridge job')
    loaded = load_model(base)
    v, _, inv, _, groups = loaded
    if cKDTree(mesh).query(v)[0].max() > .002*cell:
        raise ValueError('Model and geometry cache do not match')
    choice = 'original'
    if clean:
        keep, stats = filter_islands(v, inv[np.vstack(list(groups.values()))], cell,
                                     B, med, poses, good, depth, conflicts_only=conflicts_only)
        save(out / 'islands.json', stats)
        result['cleanup'] = {k: val for k, val in stats.items() if k != 'proposed'}
        if not keep.all():
            target = out / 'cleaned/Model'
            write_subset(base, target, loaded, keep)
            base = target
            choice = 'cleaned'
            if repair:
                loaded = load_model(base)
    training = np.setdiff1d(good, holdout(good))
    if repair and len(training) >= 3:
        geom = out / 'geometry'
        report = export_patches(job, base, geom, loaded, B, med, poses, training, depth, cell, top_gaps)
        result['patches'] = report
        if report['supported_holes']:
            compare(job, base, geom, out / 'audit', preview)
            metrics = json.loads((out / 'audit/metrics.json').read_text(encoding='utf-8'))['summary']
            result['audit'] = metrics
            if accept_geometry(metrics):
                choice = 'geometry'
    elif repair:
        result['skipped'] = 'Need at least 33 views for patching with 30 reserved views'
    result.update(choice=choice, status='keep_original' if choice == 'original' else 'review_candidate',
                  elapsed_s=round(time.perf_counter()-start, 2))
    save(out / 'decision.json', result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, help='Matching, unpatched Model from the same job')
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument('--no-clean', action='store_true', help='Keep all input components')
    cleanup.add_argument('--conflicts-only', action='store_true',
                         help='Remove islands only for repeated depth conflicts')
    parser.add_argument('--top-gaps', action='store_true', help='Also test narrow U-shaped wall notches')
    parser.add_argument('--no-repair', action='store_true', help='Only remove isolated fragments')
    parser.add_argument('--preview', type=int, nargs='+', default=[], help='Reserved frame IDs for audit PNGs')
    args = parser.parse_args()
    run(args.job, args.output, args.model, clean=not args.no_clean, conflicts_only=args.conflicts_only,
        repair=not args.no_repair, top_gaps=args.top_gaps, preview=args.preview)
