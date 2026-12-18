"""CPU unit tests for app/bridge (no GPU, network, or customer media required)."""

import sys
import unittest
from pathlib import Path

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
SEQ_DIR = APP_DIR / "sequence"
for _p in (str(BRIDGE_DIR), str(APP_DIR), str(SEQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)

from autotune import auto_tune_params, is_local_endpoint  # noqa: E402
from client import StdlibGradioSession, normalize_pass_choice, resolve_download_url  # noqa: E402
from fuse import (  # noqa: E402
    even_target_size,
    filter_depth_edges,
    mask_bright_sky,
    parse_frame_index,
    scale_intrinsics,
    select_geometric_neighbors,
)
from launcher import clean_user_path, normalize_endpoint  # noqa: E402
from offline_check import AirGapGuard  # noqa: E402
from texturing import choose_tile_layout  # noqa: E402


class ClientHelperTests(unittest.TestCase):
    def test_zero_third_party_network_imports(self):
        # Verify via AST that client.py imports ONLY Python standard library modules.
        import ast

        tree = ast.parse((BRIDGE_DIR / "client.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        non_stdlib = imported - set(sys.stdlib_module_names)
        self.assertEqual(non_stdlib, set(), f"Unexpected third-party imports: {non_stdlib}")

    def test_airgap_guard_blocks_public_ip(self):
        import socket

        with AirGapGuard(set()):
            with self.assertRaises(PermissionError):
                socket.create_connection(("1.1.1.1", 443), timeout=0.5)

    def test_state_placeholder_mapping(self):
        sess = object.__new__(StdlibGradioSession)
        sess.components = {
            1: {"type": "radio"},
            2: {"type": "state"},
            3: {"type": "slider"},
            4: {"type": "html"},
        }
        dep = {"inputs": [1, 2, 3], "outputs": [4, 2]}
        self.assertEqual(sess._insert_state_placeholders(dep, ["a", 8]), ["a", None, 8])
        self.assertEqual(sess._strip_state_outputs(dep, ["<ok>", {"hidden": 1}]), ["<ok>"])

    def test_resolve_download_url(self):
        html = '<a href="./gradio_api/file=/tmp/out.npz" download="out.npz">download</a>'
        self.assertEqual(
            resolve_download_url("http://127.0.0.1:7860", html),
            "http://127.0.0.1:7860/gradio_api/file=/tmp/out.npz",
        )
        self.assertEqual(
            resolve_download_url("http://127.0.0.1:7860/", html),
            "http://127.0.0.1:7860/gradio_api/file=/tmp/out.npz",
        )
        with self.assertRaises(RuntimeError):
            resolve_download_url("http://127.0.0.1:7860", "<p>no link</p>")

    def test_normalize_pass_choice(self):
        self.assertEqual(
            normalize_pass_choice({"value": "K_stop（第 8 轮）", "__type__": "update"}),
            "K_stop（第 8 轮）",
        )
        self.assertEqual(normalize_pass_choice("pass_4"), "pass_4")


class GeometryHelperTests(unittest.TestCase):
    def test_parse_frame_index(self):
        self.assertEqual(parse_frame_index("video_000038.png"), 38)
        self.assertEqual(parse_frame_index("000000.jpg"), 0)
        self.assertIsNone(parse_frame_index("no_digits.png"))

    def test_even_size_and_intrinsics_scaling(self):
        w, h = even_target_size(544, 960, max_side=1280)
        self.assertEqual((w, h), (544, 960))
        self.assertEqual((w % 2, h % 2), (0, 0))
        w2, h2 = even_target_size(1081, 1921, max_side=1280)
        self.assertEqual((w2 % 2, h2 % 2), (0, 0))
        self.assertLessEqual(max(w2, h2), 1280)

        K = np.array([[400.0, 0.0, 143.5], [0.0, 400.0, 255.5], [0.0, 0.0, 1.0]])
        K2 = scale_intrinsics(K, (288, 512), (576, 1024))
        np.testing.assert_allclose(K2[0, 0], 800.0)
        np.testing.assert_allclose(K2[1, 1], 800.0)
        np.testing.assert_allclose(K2[0, 2], 287.5)
        np.testing.assert_allclose(K2[1, 2], 511.5)

    def test_filter_depth_edges(self):
        z = np.full((64, 64), 1.0, dtype=np.float32)
        z[:, 32:] = 5.0
        out = filter_depth_edges(z, rel_grad_thresh=0.10)
        self.assertEqual(out[32, 32], 0.0)
        self.assertGreater(out[32, 10], 0.9)
        self.assertGreater(out[32, 54], 4.9)

    def test_mask_bright_sky_preserves_ground(self):
        rgb = np.full((100, 80, 3), [180, 190, 220], dtype=np.uint8)
        z = np.full((100, 80), 2.0, dtype=np.float32)
        out = mask_bright_sky(rgb, z, global_median=1.0)
        self.assertEqual(out[10, 40], 0.0)  # upper sky removed
        self.assertGreater(out[90, 40], 1.5)  # lower foreground kept

    def test_select_geometric_neighbors(self):
        centers = np.array([[i * 0.1, 0.0, 0.0] for i in range(12)], dtype=np.float64)
        forwards = np.tile(np.array([0.0, 0.0, 1.0]), (12, 1))
        medians = np.ones(12, dtype=np.float64)
        nbrs = select_geometric_neighbors(centers, forwards, medians, max_neighbors=6)
        self.assertEqual(len(nbrs), 12)
        self.assertGreaterEqual(len(nbrs[5]), 4)
        self.assertNotIn(5, nbrs[5])

    def test_tile_layout_fits_4k(self):
        for w, h in [(544, 960), (960, 544), (1280, 720), (720, 1280)]:
            cols, rows, tw, th, mw, mh = choose_tile_layout(w, h)
            self.assertGreaterEqual(cols * rows, 28)
            self.assertLessEqual((cols - 1) * tw + 16 + mw + 12, 4096)
            self.assertLessEqual((rows - 1) * th + 16 + mh + 12, 4096)


class LauncherAndAutoTuneTests(unittest.TestCase):
    def test_path_and_endpoint_normalization(self):
        self.assertEqual(clean_user_path('  "D:\\data\\clip 01.mp4"  '), r"D:\data\clip 01.mp4")
        self.assertEqual(normalize_endpoint("127.0.0.1:7860/"), "http://127.0.0.1:7860")
        self.assertTrue(is_local_endpoint("http://127.0.0.1:7860"))
        self.assertFalse(is_local_endpoint("http://10.0.0.5:7860"))

    def test_auto_tune_local_8gb_vs_remote(self):
        short_vid = {"duration_s": 20.0}
        long_vid = {"duration_s": 210.0}
        vram_8g = {"free_mib": 6500.0, "total_mib": 8188.0}
        p_short = auto_tune_params(short_vid, vram_8g, "http://127.0.0.1:7860")
        p_long_local = auto_tune_params(long_vid, vram_8g, "http://127.0.0.1:7860")
        p_long_remote = auto_tune_params(long_vid, vram_8g, "http://10.0.0.5:7860")

        self.assertGreater(p_short["fps"], p_long_local["fps"])
        self.assertLessEqual(p_short["max_atlases"], 3)
        self.assertGreaterEqual(p_long_local["max_atlases"], 5)
        self.assertTrue(p_long_local["low_vram"])
        self.assertEqual(p_long_local["accelerate"], "low_vram")
        self.assertFalse(p_long_remote["low_vram"])
        self.assertEqual(p_long_remote["accelerate"], "auto")

        # Very long 8-minute video (fps < 0.5): must trigger local pre-sampling instead of failing slider min=0.5.
        vlong = {"duration_s": 470.0, "size_mb": 320.0}
        p_vlong = auto_tune_params(vlong, vram_8g, "http://10.0.0.5:7860")
        self.assertLess(p_vlong["fps"], 0.5)
        self.assertTrue(p_vlong["pre_sample"])
        self.assertLessEqual(p_vlong["max_frames"], 180)
        self.assertGreaterEqual(p_vlong["max_atlases"], 6)


if __name__ == "__main__":
    unittest.main()
