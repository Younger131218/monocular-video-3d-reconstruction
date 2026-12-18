"""Integration tests for the unified V3 + Bridge + TextureLab offline pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
REPO_ROOT = APP_DIR.parent
SEQ_DIR = APP_DIR / "sequence"
for _p in (str(BRIDGE_DIR), str(APP_DIR), str(SEQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)

from demo_sample import generate as generate_demo_npz  # noqa: E402
from fuse import inspect_npz  # noqa: E402
from postprocess import accept_geometry, check_geometry_deps, render_html_report  # noqa: E402


class IntegratedGateTests(unittest.TestCase):
    def test_accept_geometry_gate(self):
        good = {
            "original_bytes_preserved": True,
            "newly_hit_pixels": 120,
            "replaced_pixels": 10,
            "changed_depth_known": 125,
            "agreement_pixels": 120,
            "conflict_pixels": 0,
            "replaced_rgb_mae": [14.0, 12.5],
        }
        self.assertTrue(accept_geometry(good))

        # Reject if foreground conflict exceeds 0.2%
        bad_conflict = dict(good, conflict_pixels=1)
        self.assertFalse(accept_geometry(bad_conflict))

        # Reject if original OBJ bytes were modified
        bad_bytes = dict(good, original_bytes_preserved=False)
        self.assertFalse(accept_geometry(bad_bytes))

        # Reject if replaced RGB MAE regressed
        bad_rgb = dict(good, replaced_rgb_mae=[10.0, 11.5])
        self.assertFalse(accept_geometry(bad_rgb))

    def test_geometry_deps_available(self):
        ok, msg = check_geometry_deps()
        self.assertTrue(ok, msg)

    def test_demo_npz_passes_strict_inspection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "中文 路径" / "demo.npz"
            p.parent.mkdir(parents=True)
            generate_demo_npz(p)
            info = inspect_npz(p)
            self.assertEqual(info["views"], 36)
            self.assertEqual(info["source"], "embedded")

            # Corrupt depth frame must be rejected
            with np.load(p, allow_pickle=False) as d:
                payload = {k: d[k].copy() for k in d.files}
            payload["depth"][0] = 0.0
            bad = Path(tmp) / "bad.npz"
            np.savez(bad, **payload)
            with self.assertRaises(ValueError):
                inspect_npz(bad)

    def test_html_report_generation_chinese_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "测试 报告"
            out.mkdir(parents=True)
            summary = {
                "status": "完成",
                "input": "demo.npz",
                "final_model": "Final/Model/roof.obj",
                "texture_choice": "接缝校正 (seams)",
                "geometry_choice": "深度支持几何补面（已通过审计）",
                "faces": 12345,
                "maps": 2,
                "backend": "cpu",
                "elapsed_s": 12.3,
                "notes": ["测试通过"],
            }
            (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
            html_path = render_html_report(out, summary)
            self.assertTrue(html_path.is_file())
            content = html_path.read_text(encoding="utf-8")
            self.assertIn("Final/Model/roof.obj", content)
            self.assertIn("接缝校正 (seams)", content)


if __name__ == "__main__":
    unittest.main()
