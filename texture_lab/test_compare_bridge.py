"""The Bridge comparator must not compare unrelated trajectories or overwrite inputs."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compare import Model
from compare_bridge import compare, source_frame


class BridgeComparisonTests(unittest.TestCase):
    def test_reject_same_names_different_pose_and_missing_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            cache = job / "sweep/dense/00_0"
            cache.mkdir(parents=True)
            poses = [dict(original="测试", T=np.eye(4).tolist())]
            (cache / "poses.json").write_text(json.dumps(poses), encoding="utf-8")
            np.savez(cache / "mesh.npz", B=np.eye(3), v=np.ones((3, 3), "f"))
            cameras = np.eye(4)[None]
            self.assertEqual(source_frame(job, ["测试"], cameras)[0], 1.0)
            cameras[0, 0, 3] = 2.0
            with self.assertRaisesRegex(ValueError, "trajectory"):
                source_frame(job, ["测试"], cameras)
            (job / "bridge_report.json").write_text(
                '{"optimize":true}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "scale.json"):
                source_frame(job, ["测试"], cameras)
            matrix = np.diag([3.0, 3.0, 3.0, 1.0])
            matrix[:3, 3] = [5.0, 3.0, 3.0]
            info = dict(
                source_units_per_unit=3.0,
                source_origin=[2.0, 0.0, 0.0],
                source_from_obj=matrix.tolist(),
            )
            (cache / "scale.json").write_text(json.dumps(info), encoding="utf-8")
            scale, _, origin = source_frame(job, ["测试"], cameras)
            self.assertEqual(scale, 3.0)
            np.testing.assert_allclose(origin, matrix[:3, 3])

    def test_preview_protects_inputs_and_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "keep.png"
            existing.write_bytes(b"keep")
            for path in (existing, root / "job/output.png", root / "file.npz"):
                with self.assertRaisesRegex(ValueError, "preview"):
                    compare(root / "file.npz", root / "job", root / "new", preview=path)
            self.assertEqual(existing.read_bytes(), b"keep")

    def test_no_shared_photo_edges(self):
        model = Model.__new__(Model)
        model.faces = np.array([[0, 1, 2]])
        model.photo = np.array([True])
        self.assertEqual(model.edge_difference(with_count=True), (None, 0))


if __name__ == "__main__":
    unittest.main()
