import unittest

import numpy as np

from repair import holdout, smooth_cap
from surfaces import candidates, evidence, edge_counts


class PatchTests(unittest.TestCase):
    def setUp(self):
        ring = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
        self.v = np.vstack([2*ring, ring])
        self.n = np.tile([0., 0., 1.], (8, 1))
        self.f = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                           [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        self.holes, _ = candidates(self.v, self.f, self.n, .1)
        self.poses = [dict(T=[[1, 0, 0, dx], [0, -1, 0, 0], [0, 0, -1, 5], [0, 0, 0, 1]],
                           K=[[20, 0, 16], [0, 20, 16], [0, 0, 1]]) for dx in (-1, 0, 1, 2, 3)]

    def support(self, depths):
        depth = np.broadcast_to(np.array(depths)[:, None, None], (len(depths), 16, 16))
        return evidence(self.v, self.holes, np.eye(3), np.zeros(3), self.poses,
                        np.arange(len(depths)), depth, .1)[0]

    def test_closed_hole_not_exterior(self):
        self.assertEqual(len(self.holes), 1)
        self.assertEqual(set(self.holes[0].ring), set(range(4, 8)))
        edges, _, counts = edge_counts(np.vstack([self.f, self.holes[0].faces]), len(self.v))
        self.assertEqual(len(edges), 4)
        self.assertEqual(counts.max(), 2)

    def test_depth_and_true_openings(self):
        self.assertTrue(self.support([5, 5, 5])['verified'])
        for d in [[5, 5], [0, 0, 0], [3, 3, 3], [8, 8, 8], [5, 5, 5, 8, 8]]:
            self.assertFalse(self.support(d)['verified'])

    def test_reject_non_horizontal(self):
        self.assertFalse(candidates(self.v, self.f, -self.n, .1)[0])
        self.assertFalse(candidates(self.v[:, [0, 2, 1]], self.f, self.n, .1)[0])

    def test_estimating_preserves_ring_and_orientation(self):
        h = self.holes[0]
        p, f, _ = smooth_cap(self.v, self.n, h, .1)
        np.testing.assert_array_equal(p[:4], self.v[h.ring])
        a, b, c = p[f].transpose(1, 0, 2)
        self.assertTrue((np.cross(b-a, c-a)[:, 2] > 0).all())
        self.assertEqual(len(edge_counts(f, len(p))[0]), 4)

    def test_holdout_partition(self):
        views = np.arange(145)
        self.assertEqual(len(np.setdiff1d(views, holdout(views))), 115)


if __name__ == '__main__':
    unittest.main()
