"""Opt-in offline comparison. The only handoff is a recommendation, never a replacement."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def select(results):
    """Prefer a geometry-preserving candidate that improves both image and seam error."""
    eligible = []
    for method, record in results.items():
        s = record['summary']
        if s['recommendation'] != 'review_candidate':
            continue
        if method == 'native':
            old, new = record['texture']['photo_atlases']
            if new > old:
                continue
        eligible.append((s['mean_mae'][1], s['edge_rgb_mae'][1], method))
    return min(eligible)[2] if eligible else 'original'


def evaluate(job, out, include_native, preview):
    if out.is_relative_to(job):
        raise ValueError('Output must be outside the source job')
    out.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    records = {}
    decision = out / 'decision.json'

    def save(choice, status):
        data = dict(status=status, choice=choice, results=records)
        decision.write_text(json.dumps(data, indent=2), encoding='utf-8')

    save('original', 'incomplete')
    methods = ['seams']
    if include_native:
        methods.append('native')
    for method in methods:
        folder, report = out / method, out / (method + '_comparison')
        subprocess.run([sys.executable, '-B', scripts / (method + '.py'), job, folder], check=True)
        extra = ['--preview', *map(str, preview)] if preview else []
        subprocess.run([sys.executable, '-B', scripts / 'compare.py', job, folder, report, *extra],
                       check=True)
        records[method] = {
            'summary': json.loads((report / 'metrics.json').read_text(encoding='utf-8'))['summary'],
            'texture': json.loads((folder / 'texture.json').read_text(encoding='utf-8')),
        }
    choice = select(records)
    save(choice, 'keep_original' if choice == 'original' else 'review_candidate')
    print('Recommended for inspection:', choice)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--native', action='store_true', help='Additionally evaluate full-resolution packing')
    parser.add_argument('--preview', type=int, nargs='+')
    args = parser.parse_args()
    evaluate(args.job.resolve(), args.output.resolve(), args.native, args.preview)
