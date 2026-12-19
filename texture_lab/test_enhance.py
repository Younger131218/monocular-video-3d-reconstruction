"""Synthetic vertical louvres. No private images or caches required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2 as cv
import numpy as np

from enhance import run
from islands import filter_islands
from local_patches import planar_holes, select_photos
from repair import PatchWriter
from retouch import load_model, read
from surfaces import edge_counts


def wall():
    # Rotate an XY fixture onto XZ. Its normal now points along +Y.
    basis = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    v = np.vstack([corners*[2, 1.6, 0], corners*[.5, 1, 0]]) @ basis.T
    n = np.tile([0., 1., 0.], (8, 1))
    f = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    cameras = []
    for i, x in enumerate(np.linspace(-.3, .3, 36)):
        T = np.eye(4)
        T[:3, :3] = np.diag([1, -1, -1]) @ basis.T
        T[:3, 3] = [x, 0., 5.]
        cameras.append(dict(T=T.tolist(), K=[[160, 0, 99.5], [0, 160, 83.5], [0, 0, 1]],
                            D=[0.]*5, name=f'{i:06d}.png'))
    return v, n, f, cameras


def make_job(job):
    v, n, f, poses = wall()
    cache = job / 'sweep/dense/00_0'
    cache.mkdir(parents=True)
    (job / 'images').mkdir()
    y, x = np.indices((168, 200))
    bgr = np.stack([np.where(y % 8 < 5, 65, 180), 60 + y//2, x//2 + 30], axis=2).astype('uint8')
    for pose in poses:
        cv.imencode('.png', bgr)[1].tofile(str(job / 'images' / pose['name']))
    (cache / 'poses.json').write_text(json.dumps(poses), encoding='utf-8')
    np.save(cache / 'depth.npy', np.full((36, 84, 100), 5, 'f'))
    np.savez(cache / 'mesh.npz', v=v, n=n, f=f, c=np.zeros_like(v), good=np.arange(36),
             B=np.eye(3), cell=.05)
    model = job / 'baked/00_0/Model'
    model.mkdir(parents=True)
    (model / 'roof.obj').write_text('# Wavefront\nmtllib roof.mtl\n', encoding='ascii')
    wr = PatchWriter(model, 0, [], 'scene')
    try:
        wr.texture('wall', bgr)
        wr.add('scene', 'wall', v, f, n, (v[:, [0, 2]] * [32, -32] + [100, 84]) / [200, 168])
    finally:
        wr.close()
    return model


class EnhancementTests(unittest.TestCase):
    def setUp(self):
        self.v, self.n, self.f, self.poses = wall()
        self.holes = planar_holes(self.v, self.f, self.n, .05)[0]

    def test_vertical_topology_and_exterior(self):
        self.assertEqual(len(self.holes), 1)
        hole = self.holes[0]
        self.assertEqual(set(hole.ring), set(range(4, 8)))
        np.testing.assert_allclose(hole.normal, [0, 1, 0])
        edges, _, counts = edge_counts(np.vstack([self.f, hole.faces]), len(self.v))
        self.assertEqual(len(edges), 4)
        self.assertEqual(counts.max(), 2)
        # An open notch, or a one-sided sheet already covering the gap.
        self.assertFalse(planar_holes(self.v, self.f[2:], self.n, .05)[0])
        self.assertFalse(planar_holes(self.v, np.vstack([self.f, hole.faces]), self.n, .05)[0])

    def test_observations_do_not_seal_openings(self):
        def photo(depth, holes=None):
            rows = select_photos(self.v, holes or self.holes, np.eye(3), np.zeros(3), self.poses,
                                 np.arange(len(depth)), depth, .05)
            return rows[0]['photo']

        good = np.full((5, 84, 100), 5., 'f')
        self.assertIsNotNone(photo(good))
        self.assertIsNone(photo(good[:2]))
        for d in (0., 2., 8., np.nan):
            self.assertIsNone(photo(np.full_like(good, d)))
        # A narrow real gap through the middle of two large triangles.
        gap = good.copy()
        gap[:, 40:44] = 9.
        self.assertIsNone(photo(gap))
        back = planar_holes(self.v, self.f[:, ::-1], -self.n, .05)[0]
        self.assertIsNone(photo(good, back))

    def test_top_notch_requires_level_shoulders_and_extra_evidence(self):
        v = np.array([[-2, 0, 1], [-.5, 0, 1], [-.5, 0, -1], [.5, 0, -1],
                      [.5, 0, 1], [2, 0, 1], [2, 0, -2], [-2, 0, -2]], float)
        f = np.array([[0, 1, 2], [0, 2, 7], [2, 3, 6], [2, 6, 7], [3, 4, 5], [3, 5, 6]])
        self.assertFalse(planar_holes(v, f, self.n, .05)[0])
        holes, _ = planar_holes(v, f, self.n, .05, top_gaps=True)
        self.assertEqual(len(holes), 1)
        self.assertEqual(holes[0].edges_closed, 2)
        for count in (4, 5):
            rows = select_photos(v, holes, np.eye(3), np.zeros(3), self.poses,
                                 np.arange(count), np.full((count, 84, 100), 5.), .05)
            self.assertEqual(rows[0]['photo'] is not None, count == 5)
        v[4, 2] -= .5
        self.assertFalse(planar_holes(v, f, self.n, .05, top_gaps=True)[0])

    def test_island_depth_and_material_seams(self):
        # All triangles have separate OBJ indices. Weld positions for connectivity only.
        v = np.vstack([self.v[self.f.ravel()], [[.1, 1., .1], [.2, 1., .1], [.1, 1., .2]]])
        faces = np.arange(len(v)).reshape(-1, 3)
        for d, remove in [(5., True), (4., False), (0., False), (2., False)]:
            depth = np.full((6, 84, 100), d, 'f')
            # A tiny face fraction budget protects small demo scenes too.
            triangles = np.vstack([np.tile(faces[:-1], (5, 1)), faces[-1]])
            keep, report = filter_islands(v, triangles, .05, np.eye(3), np.zeros(3),
                                          self.poses, np.arange(6), depth)
            self.assertTrue(keep[:-1].all())
            self.assertEqual(bool(keep[-1]), not remove)
            self.assertEqual(report['components'], 2)
            if remove:
                _, report = filter_islands(v, faces, .05, np.eye(3), np.zeros(3),
                                           self.poses, np.arange(6), depth)
                self.assertTrue(report['blocked_by_budget'])

        # Two distant, supporting frames, other views unknown. Preserve in strict mode.
        depth = np.zeros((6, 84, 100), 'f')
        depth[:2] = 4
        for strict in (False, True):
            keep, _ = filter_islands(v, triangles, .05, np.eye(3), np.zeros(3),
                                     self.poses, np.arange(6), depth, conflicts_only=strict)
            self.assertEqual(bool(keep[-1]), strict)

    def test_short_sequence_and_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            job = root / 'job'
            make_job(job)
            cache = job / 'sweep/dense/00_0'
            with np.load(cache / 'mesh.npz') as mesh:
                data = dict(mesh)
            data['good'] = np.arange(32)
            np.savez(cache / 'mesh.npz', **data)
            result = run(job, root / 'short')
            self.assertEqual(result['status'], 'keep_original')
            self.assertIn('skipped', result)
            np.save(cache / 'depth.npy', np.ones((36, 16, 16)))
            with self.assertRaises(ValueError):
                run(job, root / 'mismatch')
            decision = json.loads((root / 'mismatch/decision.json').read_text())
            self.assertEqual(decision['status'], 'incomplete')

    def test_photo_export_audit_and_immutable_input(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            job, out = root / '中文 围挡', root / 'result'
            model = make_job(job)
            original = {p.name: p.read_bytes() for p in model.iterdir()}
            result = run(job, out, preview=[0])
            self.assertEqual(result['choice'], 'geometry')
            self.assertEqual(result['patches']['wall_holes'], 1)
            self.assertEqual(result['audit']['conflict_pixels'], 0)
            self.assertGreater(result['audit']['newly_hit_pixels'], 100)
            self.assertEqual(result['audit']['boundary'], [8, 4])
            self.assertTrue((out / 'audit/view_0000.png').is_file())
            repaired = out / 'geometry/Model'
            self.assertEqual(len(load_model(repaired)[-1]), 2)
            self.assertGreater(read(repaired / 'video_01.png')[:, :, 0].std(), 20)
            self.assertEqual({p.name: p.read_bytes() for p in model.iterdir()}, original)
            with self.assertRaises(FileExistsError):
                run(job, out)
            with self.assertRaises(ValueError):
                run(job, job / 'bad')


if __name__ == '__main__':
    unittest.main()
