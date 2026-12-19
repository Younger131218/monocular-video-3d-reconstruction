"""CPU regressions for optional Bridge geometry and photo selection."""

import sys
import unittest
from pathlib import Path

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parent
for directory in (BRIDGE_DIR, BRIDGE_DIR.parent, BRIDGE_DIR.parent / "sequence"):
    if str(directory) not in sys.path:
        sys.path.insert(1, str(directory))

import cpu_backend  # noqa: E402
import reproject  # noqa: E402
from bridge import bridge_quality as geometry, photo_quality as photo  # noqa: E402
from fuse import build_transforms, scale_intrinsics  # noqa: E402
from reproject import clean_geometry, projection_matrix  # noqa: E402


class ScaleTests(unittest.TestCase):
    def test_unsupported_camera_and_empty_depth_rejected(self):
        K, T = np.eye(3)[None], np.eye(4)[None]
        geometry.check_cameras(K, T)
        K[0, 0, 1] = 0.05
        with self.assertRaisesRegex(ValueError, "skew"):
            geometry.check_cameras(K, T)
        T[0, 1, 1] = -1
        with self.assertRaisesRegex(ValueError, "rigid"):
            geometry.check_cameras(np.eye(3)[None], T)
        with self.assertRaisesRegex(ValueError, "positive"):
            geometry.normalize_scene(np.zeros((1, 10, 10)), T)

    def test_global_normalization_and_export_roundtrip(self):
        basis = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
        for factor in (1e-5, 1.0, 1e5):
            depth = np.array([[[0, 2]], [[0, 6]]], "f") * factor
            poses = np.tile(np.eye(4), (2, 1, 1))
            poses[:, :3, 3] = np.array([[15, 20, 30], [17, 18, 30]]) * factor
            scale, origin = geometry.normalize_scene(depth, poses)
            np.testing.assert_allclose(depth[:, 0, 1], [0.5, 1.5])
            np.testing.assert_allclose(poses[:, :3, 3], [[0, 0, 0], [0.5, -0.5, 0]])
            points = np.array([[1, 2, 3], [3, 4, 5], [1, 6, 7]], "f")
            matrix = geometry.source_from_obj(scale, origin, points, basis)
            local = (points - np.median(points, 0)) @ basis.T
            np.testing.assert_allclose(
                local @ matrix[:3, :3].T + matrix[:3, 3], origin + points * scale
            )

    def test_pinhole_matches_ptx_and_does_not_modify_pose(self):
        K = scale_intrinsics(
            [[420, 0, 255.5], [0, 420, 191.5], [0, 0, 1]], (512, 384), (1280, 720)
        )
        np.testing.assert_allclose(K.diagonal(), [1050, 787.5, 1])
        T = np.eye(4)
        T[:3, 3] = [0.2, -0.2, 0.4]
        pose = dict(K=K.tolist(), D=[0.0] * 5, T=T.tolist())
        pts = np.array([[0.4, -0.3, 2], [1, 0.9, 4]])
        ideal, tile, z = photo.project(pts, T, K, np.array([0.5, 0.5]))
        kernel = projection_matrix(pose)
        pc = pts @ kernel[:, :3].T + kernel[:, 3]
        np.testing.assert_allclose(pc[:, 2], z)
        np.testing.assert_allclose(pc[:, :2] / z[:, None] * K[0, 0] + K[:2, 2], ideal)
        np.testing.assert_allclose(tile, (ideal + 0.5) / 2 - 0.5)
        np.testing.assert_array_equal(pose["T"], T)
        pose["D"][0] = 0.15
        np.testing.assert_allclose(projection_matrix(pose), T[:3])


class StructureTests(unittest.TestCase):
    def test_hidden_layer_rechecked_without_deleting_supported_or_unknown_faces(self):
        occluder = [200, 0, 190, 200, 1, 0, 1, 200]
        unknown = [0] * 8
        supported = [200, 180, 5, 200, 3, 2, 0, 100]
        initial = np.array([occluder, supported, unknown, unknown])
        revealed = np.array([supported, occluder, unknown])
        done = np.array([supported, unknown])
        faces = np.arange(12).reshape(-1, 3)
        calls = []
        responses = iter([initial, initial, revealed, done])

        def votes(vertices, active, *args):
            calls.append(active)
            return next(responses)

        self.addCleanup(setattr, reproject, "_geometry_votes", reproject._geometry_votes)
        reproject._geometry_votes = votes
        np.testing.assert_array_equal(
            clean_geometry(None, faces, None, None, None, 1), np.ones(4, bool)
        )
        self.assertEqual(len(calls), 1)
        result = clean_geometry(None, faces, None, None, None, 1, check_hidden=True)
        np.testing.assert_array_equal(result, [False, True, False, True])
        np.testing.assert_array_equal(calls[-1], faces[[1, 3]])
        self.assertEqual(len(calls), 4)

    def test_border_column_is_not_a_broad_surface(self):
        z = np.full((17, 17), 2.0, "f")
        z[:, :5] = 1.0
        np.testing.assert_array_equal(geometry.supported_depth(z, 0.11), z)

    def test_gap_width_is_unit_invariant(self):
        for scale in (1e-5, 1.0, 2.0, 1e5):
            z = np.full((32, 64), scale, "f")
            z[:, 31:33] = 0
            np.testing.assert_array_equal(geometry.supported_depth(z, 0.11), z)

    def test_thin_columns_survive_both_filters_and_invalid_pixels_stay_empty(self):
        for width in (2, 5):
            z = np.full((17, 17), 2.0, "f")
            z[:, 6 : 6 + width] = 1.0
            z[4, 2] = np.nan
            z[11, 3] = 0.25
            out = geometry.smooth_depth(geometry.supported_depth(z, 0.11))
            np.testing.assert_allclose(out[:, 6 : 6 + width], 1.0)
            self.assertEqual(out[4, 2], 0.0)
            self.assertEqual(out[11, 3], 0.0)

    def test_broad_edge_trims_only_one_foreground_pixel(self):
        z = np.ones((20, 30), "f")
        z[:, 15:] = 2.0
        out = geometry.supported_depth(z, 0.11)
        np.testing.assert_array_equal(np.flatnonzero(out[10] == 0), [14])

    def test_near_rescue_requires_two_distinct_conflicts(self):
        n = 7
        depth = np.full((n, 32, 32), 5.0, "f")
        depth[0, 14:18, 14:18] = 1.0
        cameras = np.tile(np.eye(4), (n, 1, 1))
        cameras[:, 0, 3] = np.arange(n) * 0.1
        neighbors = [list(range(1, n))] + [[] for _ in range(n - 1)]
        tr = build_transforms([np.eye(3)] * n, cameras, neighbors)
        verified = cpu_backend.agree(depth, neighbors, tr, 5.0, tol_scale=0.075)
        keep = (verified == 0) & (depth < 4.75)
        self.assertEqual(keep.sum(), 16)
        centers = -cameras[:, :3, 3].copy()
        same = centers.copy()
        same[2] = centers[1]
        mixed = depth.copy()
        mixed[1] = mixed[4:] = 0.0
        self.assertEqual(
            geometry.prune_near_conflicts(keep.copy(), mixed, tr, same, 5.0), 16
        )
        self.assertEqual(
            geometry.prune_near_conflicts(keep.copy(), depth, tr, centers, 5.0), 16
        )
        repeated = centers.copy()
        repeated[1:] = centers[1]
        self.assertEqual(
            geometry.prune_near_conflicts(keep.copy(), depth, tr, repeated, 5.0), 0
        )
        depth[2:] = 0.0
        depth[3] = 0.5
        self.assertEqual(
            geometry.prune_near_conflicts(keep, depth, tr, centers, 5.0), 0
        )
        self.assertEqual(keep.sum(), 16)


class PhotoTests(unittest.TestCase):
    def test_occlusion_at_inner_point_and_unknown(self):
        depth = np.zeros((16, 16), "f")
        xy = np.array([[[4, 4], [22, 4], [4, 22]]], "f")
        z = np.array([[2, 4, 4]], "f")
        depth[5, 5] = 3.0
        center, expected, blocked = photo.visible_samples(depth, xy, z)
        self.assertFalse(blocked[0])
        np.testing.assert_allclose(center, expected)
        depth[3, 3] = 1.0
        self.assertTrue(photo.visible_samples(depth, xy, z)[2][0])
        depth.fill(8.0)
        self.assertTrue(photo.visible_samples(depth, xy, z)[2][0])
        depth.fill(0.0)
        self.assertFalse(photo.visible_samples(depth, xy, z)[2][0])

    def test_sharp_folds_point_contacts_and_nonmanifold_edges_do_not_vote(self):
        faces = np.array([[0, 1, 2], [2, 1, 3], [0, 4, 5], [1, 0, 6]], "i")
        normals = np.array([[0, 0, 1]] * 3 + [[1, 0, 0]], "f")
        graph = photo.surface_neighbors(faces, normals)
        self.assertEqual(graph.nnz, 2)
        self.assertEqual(graph[0, 1], 1.0)
        graph = photo.surface_neighbors(
            np.vstack([faces, [1, 2, 7]]), np.vstack([normals, [0, 0, 1]])
        )
        self.assertEqual(graph.nnz, 0)

    def test_blockwise_labels_match_dense_including_ties_and_fallback(self):
        faces = np.array([[i, i + 1, i + 2] for i in range(32)], "i")
        graph = photo.surface_neighbors(
            faces, np.tile([0.0, 0.0, 1.0], (len(faces), 1))
        )
        scores = np.random.default_rng(7).random((19, 32), dtype="f")
        scores[:, 0] = 0
        scores[:, 1:3] = 0.001
        scores[[0, 17], :] = scores[0]
        prior = (scores / (scores.max(0) + 1e-8)).T
        den = np.maximum(1, np.asarray(graph.sum(1)))
        smooth = prior
        for _ in range(8):
            smooth = prior * (0.04 + 0.96 * (graph @ smooth) / den)
        expected = smooth.argmax(1)
        expected[scores.max(0) < 0.006] = -1
        for block_size in (1, 8, 19):
            np.testing.assert_array_equal(
                photo.photo_labels(scores, graph, block_size), expected
            )
        self.assertEqual(photo.photo_labels(np.ones_like(scores), graph).max(), 0)

    def test_uv_reprojection_uses_only_the_winning_camera(self):
        v = np.array([[1, 2, 1], [0, 2, 1], [1, 1, 1], [0, 1, 1]], "f")
        faces = np.array([[0, 1, 2], [1, 2, 3], [0, 2, 3]], "i")
        cameras = [(np.eye(4), np.eye(3), np.ones(2), np.array([k, k])) for k in (2, 5)]
        uv = photo.winner_uv(v, faces, np.array([1, 0, -1]), cameras)
        np.testing.assert_allclose(uv[0], v[faces[0], :2] + 5)
        np.testing.assert_allclose(uv[1], v[faces[1], :2] + 2)
        self.assertTrue((uv[2] == -1).all())


if __name__ == "__main__":
    unittest.main()
