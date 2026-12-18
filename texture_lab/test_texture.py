import unittest

import numpy as np

from coherence import choose, proposals, restore_detail, shared_edges
from retouch import layout, offset, project, slots
from compare import recommendation
from native import islands, native_tile, pack
from seams import level, paired_segments, samples
from review import select


class TextureTests(unittest.TestCase):
    def test_selection_keeps_baseline_and_respects_atlas_budget(self):
        def record(mean, maps, result='review_candidate'):
            return dict(summary=dict(recommendation=result, mean_mae=[13, mean],
                                     edge_rgb_mae=[2, 1]), texture=dict(photo_atlases=[5, maps]))
        self.assertEqual(select({}), 'original')
        self.assertEqual(select(dict(seams=record(12, 5, 'keep_original'))), 'original')
        self.assertEqual(select(dict(seams=record(12, 5), native=record(11, 6))), 'seams')
        self.assertEqual(select(dict(seams=record(12, 5), native=record(11, 3))), 'native')

    def test_island_packing(self):
        sizes = np.array([[7, 4], [3, 5], [2, 2], [4, 2], [8, 8]])
        dest = pack(sizes, side=8)
        marks = np.zeros((dest[:, 0].max()+1, 8, 8), 'i')
        for (i, x, y), (w, h) in zip(dest, sizes):
            self.assertTrue(x+w <= 8 and y+h <= 8)
            marks[i, y:y+h, x:x+w] += 1
        self.assertEqual(marks.max(), 1)
        with self.assertRaises(ValueError):
            pack(np.array([[8, 9]]), side=8)

    def test_islands_preserve_subpixel_uv(self):
        f = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
        xy = np.array([[1, 1], [5, 1], [1, 4], [5, 4], [7, 1], [9, 1], [7, 5]]) + .37
        src, start, sizes, placed, uv, mat = islands(f, xy, np.array([0, 0, 2]), 12)
        self.assertEqual(len(src), 2)
        np.testing.assert_allclose(np.diff(uv*4096, axis=1), np.diff(xy[f], axis=1))
        with self.assertRaises(ValueError):
            islands(f, xy, np.array([0, 1, 2]), 12)

    def test_same_resolution_keeps_pixels(self):
        a = np.full((30, 20, 3), 120, 'uint8')
        np.testing.assert_array_equal(native_tile(a+30, a, .7), a)

    def test_both_sides_agree_on_edge_direction(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
        f = np.array([[0, 1, 2], [2, 1, 3]])
        uv = (v[f, :2]*12 + 10) / 4096
        mat = np.array([0, 1])
        a, b, x, y, count = paired_segments(f, v, uv, mat)
        self.assertEqual(count, 1)
        (p, _), (q, _) = samples(a, b, x, y)
        np.testing.assert_allclose(p, q)
        self.assertGreater(p.min(), 9.5)
        self.assertLess(p.max(), 21.5)
        images = [np.full((32, 32, 3), val, 'uint8') for val in (100, 140)]
        before, after = level(v, f, uv, mat, images)['bilinear_seam_mae']
        self.assertLess(after, before)
        self.assertEqual(images[0][0, 0, 0], 100)
        self.assertEqual(level(v, f, uv, np.zeros(2, 'i'), images)['samples'], 0)

    def test_regression_and_incomplete_evaluation(self):
        data = dict(geometry_identical=True, views=30, views_with_hits=30, mean_mae=[9., 8.],
                    median_mae=[8., 8.], edge_rgb_mae=[5., 4.])
        self.assertEqual(recommendation(data), 'review_candidate')
        for change in [dict(views_with_hits=29), dict(mean_mae=[9., 10.]),
                       dict(geometry_identical=False), dict(median_mae=[8., 9.])]:
            self.assertEqual(recommendation(data | change), 'keep_original')

    def test_avoid_corner_and_nonmanifold(self):
        f = np.array([[0, 1, 2], [2, 3, 4], [0, 1, 5], [1, 0, 6]])
        self.assertEqual(len(shared_edges(f)[0]), 0)

    def test_sharp_fold(self):
        f = np.array([[0, 1, 2], [1, 0, 3]])
        normals = np.array([[0., 0., 1.], [0., 1., 0.]])
        s, _ = proposals(f, normals, np.array([0, 1]))
        np.testing.assert_array_equal(s.toarray(), np.eye(2))

    def test_visibility_veto(self):
        f = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4]])
        old = np.array([0, 1, 1])
        s, _ = proposals(f, np.tile([0., 0., 1.], (3, 1)), old)
        np.testing.assert_array_equal(choose(s, old, lambda k, i: 1.), [1, 1, 1])
        np.testing.assert_array_equal(choose(s, old, lambda k, i: old[i] == k), old)

    def test_tile_roundtrip(self):
        for w, h in [(1280, 720), (544, 960), (960, 960)]:
            g = layout(w, h)
            for i in (0, 1, 27, 28, 139):
                p = offset(i, g)
                self.assertTrue(np.all(p + g[-2:] + 12 <= 4096))
                uv = (np.array([[2, 2], [4, 2], [3, 4]]) + p) / 4096
                self.assertEqual(slots(uv[None], i // 28, g)[0], i)

    def test_pixel_center(self):
        pose = dict(T=np.eye(4), K=[[20, 0, 4], [0, 10, 2], [0, 0, 1]])
        xy, z = project(np.array([[1., 1., 2.]]), pose)
        np.testing.assert_allclose(xy, [[14.5, 7.5]])
        self.assertEqual(z[0], 2.)

    def test_no_flat_region_boost(self):
        a = np.full((16, 16, 3), 20, 'uint8')
        np.testing.assert_array_equal(restore_detail(a, a + 80, .8), a)


if __name__ == '__main__':
    unittest.main()
