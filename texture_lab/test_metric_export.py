"""Calibration of a known segment must preserve the source and all UV/material data."""

import tempfile
import unittest
from pathlib import Path

from metric_export import export, reference_length


class MetricTests(unittest.TestCase):
    def test_scale_and_preserve_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "模型"
            model.mkdir()
            obj = model / "roof.obj"
            suffix = b"vt 0 1\nvn 0 0 1\nusemtl photos\nf 1 2 3\n"
            original = b"mtllib roof.mtl\nv 1 2 3\nv 4 6 3\nv 4 6 4\n" + suffix
            obj.write_bytes(original)
            (model / "roof.mtl").write_bytes(b"newmtl photos\nmap_Kd photos.png\n")
            (model / "photos.png").write_bytes(b"test map")
            output = model.with_name("米制")
            info = export(model, output, [1, 2], 10.0)
            self.assertEqual(info["meters_per_obj_unit"], 2)
            self.assertEqual(reference_length(output / "roof.obj", [2, 3]), 2.0)
            self.assertTrue((output / "roof.obj").read_bytes().endswith(suffix))
            self.assertEqual(obj.read_bytes(), original)
            for filename in ("roof.mtl", "photos.png"):
                self.assertEqual(
                    (model / filename).read_bytes(), (output / filename).read_bytes()
                )
            with self.assertRaises(ValueError):
                export(model, output, [1, 2], 1.0)

    def test_reject_degenerate_baseline_or_length_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "source"
            model.mkdir()
            (model / "roof.obj").write_bytes(b"v 1 1 1\nv 1 1 1\n")
            output = model.with_name("metric")
            for ids, length in [([1, 2], 1.0), ([1, 3], 1.0), ([1, 2], float("nan"))]:
                with self.assertRaises(ValueError):
                    export(model, output, ids, length)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
