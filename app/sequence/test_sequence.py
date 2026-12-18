"""Small local CPU regressions. No video, GPU, network, or customer files needed."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from align import discard_overlap
from base import o3
from fast_sift import features
from patches import bridge


class GeometryChecks(unittest.TestCase):
    def setUp(self):
        square = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype="f")
        self.v = np.vstack([3 * square, square])
        self.n = np.tile(np.array([0.0, 0.0, 1.0], dtype="f"), (8, 1))
        self.c = np.full((8, 3), 0.5, dtype="f")
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
        self.f = np.array(faces, dtype="i")

    def test_only_small_inner_hole(self):
        patch, count = bridge(self.v, self.f, self.n, self.c, 1.0)
        self.assertEqual((len(patch), count), (2, 1))
        self.assertEqual(set(patch.ravel()), {4, 5, 6, 7})
        a, b, c = self.v[patch].transpose(1, 0, 2)
        self.assertTrue(np.all(np.cross(b - a, c - a)[:, 2] > 0))
        self.assertEqual(len(bridge(self.v, self.f, self.n, self.c, 0.01)[0]), 0)

    def test_color_boundary(self):
        self.c[4:6] = 1
        self.c[6:8] = 0
        self.assertEqual(len(bridge(self.v, self.f, self.n, self.c, 1.0)[0]), 0)

    def test_overlap_respects_orientation_and_depth(self):
        o = o3()
        scene = o.t.geometry.RaycastingScene(1)
        xyz = self.v[:3].copy()
        face = np.array([[0, 1, 2]], dtype=np.uint32)
        scene.add_triangles(o.core.Tensor(xyz), o.core.Tensor(face))
        prev = [(scene, xyz.min(0), xyz.max(0), 0.1)]
        pts = xyz.astype("d")
        self.assertTrue(discard_overlap(pts, face, prev, 0.1)[0])
        self.assertFalse(discard_overlap(pts, face[:, ::-1], prev, 0.1)[0])
        self.assertFalse(discard_overlap(pts + [0.0, 0.0, 0.2], face, prev, 0.1)[0])
        pts[0, 2] = 0.15
        self.assertFalse(discard_overlap(pts, face, prev, 0.1)[0])


class FeatureChecks(unittest.TestCase):
    def test_flat_and_textured(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.png"
            cv.imencode(".png", np.zeros((160, 160), dtype="uint8"))[1].tofile(p)
            xy, d = features(p, 300)
            self.assertEqual((xy.shape, d.shape), ((0, 2), (0, 128)))
            data = np.random.default_rng(2026).integers(
                0, 256, (256, 256), dtype=np.uint8
            )
            cv.imencode(".png", data)[1].tofile(p)
            xy, d = features(p, 300)
            self.assertGreater(len(d), 10)
            self.assertEqual(xy.shape, (len(d), 2))
            self.assertEqual(d.shape[1], 128)
            self.assertEqual(d.dtype, np.dtype("uint8"))
            np.testing.assert_allclose(
                np.linalg.norm(d.astype("f"), axis=1), 512, atol=3
            )


if __name__ == "__main__":
    unittest.main()
