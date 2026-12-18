"""Comprehensive offline runtime, dependency, unit-test, and hardware self-check for the
integrated Windows x64 monocular 3D reconstruction suite (V3 + Bridge + TextureLab).
"""

from __future__ import annotations

import argparse
import ctypes as c
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_paths(root: Path) -> None:
    for rel in ("app", "app/sequence", "app/bridge", "texture_lab"):
        p = str((root / rel).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)


def _check_cuda(seq_dir: Path) -> dict:
    info: dict = {
        "available": False,
        "driver_version": None,
        "device_count": 0,
        "devices": [],
        "ptx_loaded": [],
        "error": None,
    }
    try:
        cu = c.WinDLL("nvcuda.dll")
    except OSError as exc:
        info["error"] = f"无法加载 nvcuda.dll（未安装 NVIDIA 显卡驱动或无 NVIDIA GPU）: {exc}"
        return info

    def call(fn: str, *args) -> None:
        err = getattr(cu, fn)(*args)
        if err:
            name = c.c_char_p()
            try:
                cu.cuGetErrorName(err, c.byref(name))
                detail = name.value.decode("ascii", "replace") if name.value else str(err)
            except Exception:
                detail = str(err)
            raise RuntimeError(f"{fn} failed: {detail} ({err})")

    ctx = c.c_void_p()
    loaded_mods: list[c.c_void_p] = []
    try:
        call("cuInit", 0)
        drv = c.c_int()
        call("cuDriverGetVersion", c.byref(drv))
        info["driver_version"] = f"{drv.value // 1000}.{(drv.value % 1000) // 10}"

        count = c.c_int()
        call("cuDeviceGetCount", c.byref(count))
        info["device_count"] = count.value
        if count.value < 1:
            info["error"] = "未检测到可用 CUDA GPU 设备"
            return info

        for idx in range(count.value):
            dev = c.c_int()
            call("cuDeviceGet", c.byref(dev), c.c_int(idx))
            buf = c.create_string_buffer(256)
            call("cuDeviceGetName", buf, c.c_int(256), dev)
            major = c.c_int()
            minor = c.c_int()
            call("cuDeviceGetAttribute", c.byref(major), c.c_int(75), dev)
            call("cuDeviceGetAttribute", c.byref(minor), c.c_int(76), dev)
            mem = c.c_size_t()
            call("cuDeviceTotalMem_v2", c.byref(mem), dev)
            info["devices"].append(
                {
                    "index": idx,
                    "name": buf.value.decode("utf-8", "replace"),
                    "compute_capability": f"{major.value}.{minor.value}",
                    "vram_gb": round(mem.value / (1024**3), 2),
                }
            )

        call("cuDevicePrimaryCtxRetain", c.byref(ctx), c.c_int(0))
        call("cuCtxSetCurrent", ctx)
        for ptx_name in ("sift.ptx", "plane.ptx", "reproject.ptx"):
            ptx_path = seq_dir / ptx_name
            if not ptx_path.is_file():
                raise FileNotFoundError(f"缺少预编译内核: {ptx_path}")
            mod = c.c_void_p()
            call("cuModuleLoadData", c.byref(mod), ptx_path.read_bytes())
            loaded_mods.append(mod)
            info["ptx_loaded"].append(ptx_name)

        info["available"] = True
    except Exception as exc:
        info["error"] = str(exc)
    finally:
        for mod in loaded_mods:
            try:
                cu.cuModuleUnload(mod)
            except Exception:
                pass
        if ctx.value:
            try:
                cu.cuCtxSetCurrent(None)
                cu.cuDevicePrimaryCtxRelease_v2(c.c_int(0))
            except Exception:
                pass
    return info


def _verify_sha256(root: Path) -> tuple[bool, str]:
    manifest = root / "SHA256SUMS.txt"
    if not manifest.is_file():
        return True, "未发现 SHA256SUMS.txt，跳过文件哈希核验"
    lines = [
        line.strip()
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for line in lines:
        parts = line.split("  ", 1)
        if len(parts) != 2:
            return False, f"SHA256SUMS.txt 格式错误: {line}"
        expected, rel = parts
        target = root / rel
        if not target.is_file():
            return False, f"文件缺失: {rel}"
        with target.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual.lower() != expected.lower():
            return False, f"哈希不一致: {rel}"
    return True, f"已核验 {len(lines)} 个关键文件 SHA-256 完整无损"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Return non-zero if NVIDIA CUDA GPU or PTX load check fails",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip CPU regression unit tests",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA256SUMS.txt integrity check",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary at the end",
    )
    args = parser.parse_args()

    root = _repo_root()
    _ensure_paths(root)
    runtime_dir = root / "runtime"
    bundled = runtime_dir.is_dir()

    print("=== 单目视频三维重建 · 整合版离线运行环境自检 (V3 + Bridge + TextureLab) ===")
    print(f"根目录: {root}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"隔离模式: {'是' if sys.flags.isolated else '否'} | 内置运行库: {'是' if bundled else '否'}")
    if len(str(root)) > 120:
        print(
            f"  [WARN] 当前目录路径较长 ({len(str(root))} 字符)，Windows 下可能导致 DLL 加载超长报错；"
            "建议将离线包解压到较短路径（如 D:\\Recon3D）。"
        )

    import cv2 as cv
    import numpy as np
    import open3d as o3d
    import pycolmap as pc
    import scipy
    import shapely
    from scipy.spatial import cKDTree
    from scipy.stats import binned_statistic_2d

    _ = (cKDTree, binned_statistic_2d)

    libs = {
        "numpy": np,
        "cv2": cv,
        "scipy": scipy,
        "pycolmap": pc,
        "open3d": o3d,
        "shapely": shapely,
    }
    versions: dict[str, str] = {}
    for name, mod in libs.items():
        mod_path = Path(mod.__file__).resolve()
        ver = getattr(mod, "__version__", "unknown")
        versions[name] = str(ver)
        if bundled and not mod_path.is_relative_to(runtime_dir.resolve()):
            raise RuntimeError(f"隔离校验失败: {name} 未从内置 runtime 加载 ({mod_path})")
        print(f"  [OK] {name:<10} {ver:<12} <- {mod_path}")

    assert hasattr(shapely, "constrained_delaunay_triangles"), "Shapely 缺少约束 Delaunay 三角化能力"
    geos_ver = ".".join(map(str, shapely.geos_version))
    print(f"  [OK] Shapely + GEOS {geos_ver} 几何补面三角化组件可用")

    assert cv.videoio_registry.hasBackend(cv.CAP_FFMPEG), "OpenCV 缺少 FFmpeg 视频解码后端"
    print("  [OK] OpenCV FFmpeg 视频解码后端可用")

    # Open3D CPU raycasting + TSDF check
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor([[0, 1, 2]], dtype=o3d.core.Dtype.UInt32),
    )
    hit = scene.cast_rays(o3d.core.Tensor([[0.1, 0.1, 1.0, 0.0, 0.0, -1.0]], dtype=o3d.core.Dtype.Float32))
    assert abs(float(hit["t_hit"].numpy()[0]) - 1.0) < 1e-3, "Open3D Raycasting 异常"
    _vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.05,
        sdf_trunc=0.15,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    print("  [OK] Open3D CPU 射线求交与 TSDF 融合模块可用")

    # Writable directory + SQLite / pycolmap database smoke test
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        db_path = Path(tmp) / "smoke.db"
        db = pc.Database.open(db_path)
        db.close()
        assert db_path.is_file()
    print("  [OK] 目录可写且 pycolmap SQLite 数据库读写正常")

    # Optional SHA-256 verification
    sha_msg = "已跳过 SHA-256 核验"
    if not args.skip_sha256:
        sha_ok, sha_msg = _verify_sha256(root)
        if not sha_ok:
            print(f"  [FAIL] {sha_msg}")
            return 2
        print(f"  [OK] {sha_msg}")

    # Run all CPU unit test suites (V3 + Bridge + TextureLab)
    unit_ok = True
    if not args.skip_tests:
        loader = unittest.defaultTestLoader
        suite = unittest.TestSuite()
        for folder, pattern in (
            (root / "app" / "sequence", "test_sequence.py"),
            (root / "app" / "bridge", "test_*.py"),
            (root / "texture_lab", "test_*.py"),
        ):
            if folder.is_dir():
                suite.addTests(loader.discover(str(folder), pattern=pattern, top_level_dir=str(folder)))
        runner = unittest.TextTestRunner(verbosity=1)
        res = runner.run(suite)
        unit_ok = res.wasSuccessful()
        if not unit_ok:
            print("  [FAIL] 核心算法回归单测未全部通过")
            return 3
        print(f"  [OK] 全部核心算法回归单测通过 ({res.testsRun} 项)")

    # CUDA & PTX check
    cuda = _check_cuda(root / "app" / "sequence")
    if cuda["available"]:
        dev0 = cuda["devices"][0]
        print(
            f"  [OK] CUDA GPU 就绪: {dev0['name']} | 算力 {dev0['compute_capability']} | "
            f"显存 {dev0['vram_gb']} GB | 驱动支持 CUDA {cuda['driver_version']}"
        )
        print(f"  [OK] 预编译 PTX 内核加载成功: {', '.join(cuda['ptx_loaded'])}")
        mode_summary = "全功能就绪（CUDA GPU 加速 + CPU 自动回退 + 贴图优化 + 几何补面）"
    else:
        print(f"  [WARN] CUDA 不可用: {cuda['error']}")
        print("  [INFO] 当前机器仍可离线运行：NPZ 整合管线（自动 CPU 回退）、贴图优化、几何补面以及纯视频 CPU 通用重建。")
        print("  [INFO] 如需启用 GPU 加速，请安装支持 CUDA 11.8+ (R520+) 的 NVIDIA 显卡驱动且显卡算力 >= 7.5。")
        mode_summary = "CPU 离线全功能就绪（GPU 加速不可用，已支持自动 CPU 回退）"

    summary = {
        "ok": True if (cuda["available"] or not args.require_gpu) else False,
        "python": sys.version.split()[0],
        "bundled_runtime": bundled,
        "isolated": bool(sys.flags.isolated),
        "versions": versions,
        "geos": geos_ver,
        "sha256": sha_msg,
        "unit_tests_passed": unit_ok,
        "cuda": cuda,
        "summary": mode_summary,
    }
    print(f"=== 结论: {mode_summary} ===")
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.require_gpu and not cuda["available"]:
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
