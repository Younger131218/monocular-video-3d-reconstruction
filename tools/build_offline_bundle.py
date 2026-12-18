"""Build a self-contained Windows x64 offline portable bundle for the integrated
monocular 3D reconstruction suite (Base V3 + Gemini Bridge + Codex TextureLab).

Usage (from repository root with Python 3.11):
    py -3.11 -B -u tools/build_offline_bundle.py
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

BUNDLE_NAME = "monocular-video-3d-reconstruction-v3.1-integrated-offline-win64"
ZIP_TOP_DIR = "Recon3D"

SKIP_DIRS = {
    "test",
    "tests",
    "__pycache__",
    "site-packages",
    "idlelib",
    "ensurepip",
    "tkinter",
    "turtledemo",
    "venv",
    "lib2to3",
}
SKIP_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".bak",
    ".whl",
    ".pdb",
    ".ico",
    ".cat",
    ".lib",
    ".url",
    ".lnk",
}
SKIP_PREFIXES = ("_ctypes_test", "tcl86", "tk86", "_tkinter")


def _cp(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree_filtered(src: Path, dst: Path) -> None:
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src)
        if set(rel.parts) & SKIP_DIRS:
            continue
        if item.suffix.lower() in SKIP_SUFFIXES or item.name.startswith(SKIP_PREFIXES):
            continue
        _cp(item, dst / rel)


def _git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _build_runtime(runtime_dir: Path) -> dict[str, str]:
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(
            f"请使用 Python 3.11 构建离线包，当前解释器为 {sys.version.split()[0]}"
        )
    py_root = Path(sys.base_prefix)
    site_pkgs = py_root / "Lib" / "site-packages"
    pkg_dst = runtime_dir / "pkg"

    root_files = [
        "python.exe",
        "python311.dll",
        "python3.dll",
        "LICENSE.txt",
        "vcomp140.dll",
        "concrt140.dll",
        "vcamp140.dll",
        "vccorlib140.dll",
        *[p.name for p in sorted(py_root.glob("msvcp140*.dll"))],
        *[p.name for p in sorted(py_root.glob("vcruntime140*.dll"))],
    ]
    seen: set[str] = set()
    for name in root_files:
        if name in seen:
            continue
        seen.add(name)
        src = py_root / name
        if src.is_file():
            _cp(src, runtime_dir / name)

    _copy_tree_filtered(py_root / "DLLs", runtime_dir / "DLLs")
    _copy_tree_filtered(py_root / "Lib", runtime_dir / "Lib")

    for pkg_name in (
        "numpy",
        "scipy",
        "pycolmap",
        "cv2",
        "shapely",
        "numpy.libs",
        "scipy.libs",
        "pycolmap.libs",
        "shapely.libs",
    ):
        src = site_pkgs / pkg_name
        if not src.is_dir():
            raise FileNotFoundError(f"缺少依赖目录: {src}")
        _copy_tree_filtered(src, pkg_dst / pkg_name)

    # Open3D CPU isolated distribution (avoids pulling dash/flask/plotly/jupyter)
    open3d_src = site_pkgs / "open3d"
    _copy_tree_filtered(open3d_src / "cpu", pkg_dst / "open3d" / "cpu")
    _cp(open3d_src / "tbb12.dll", pkg_dst / "open3d" / "tbb12.dll")

    import cv2
    import numpy
    import open3d
    import pycolmap
    import scipy
    import shapely

    open3d_ver = getattr(open3d, "__version__", "0.19.0")
    (pkg_dst / "open3d" / "__init__.py").write_text(
        f"""# Open3D CPU import entry for this isolated offline distribution.
# Full MIT license text is preserved under open3d-{open3d_ver}.dist-info.
import os
from pathlib import Path

_dll_dir = os.add_dll_directory(str(Path(__file__).resolve().parent))
from open3d.cpu.pybind import core, camera, data, geometry, io, pipelines, utility, t

__version__ = {open3d_ver!r}
""",
        encoding="utf-8",
    )

    # Preserve package license and metadata files
    for dist_prefix in ("numpy", "scipy", "pycolmap", "opencv_python", "open3d", "shapely"):
        matches = sorted(site_pkgs.glob(f"{dist_prefix}-*.dist-info"))
        if not matches:
            raise FileNotFoundError(f"缺少 dist-info: {dist_prefix}")
        dist_dir = matches[0]
        for f in dist_dir.rglob("*"):
            if not f.is_file():
                continue
            low = str(f).lower()
            if (
                "license" in low
                or "notice" in low
                or "copying" in low
                or f.name in ("METADATA", "AUTHORS", "AUTHORS.txt")
            ):
                _cp(f, pkg_dst / dist_dir.name / f.relative_to(dist_dir))

    # Isolated sys.path config: resolves app, app/sequence, app/bridge, and texture_lab cleanly
    # in both main scripts and ProcessPoolExecutor / subprocess workers.
    (runtime_dir / "python311._pth").write_text(
        ".\nDLLs\nLib\npkg\n../app\n../app/sequence\n../app/bridge\n../texture_lab\n",
        encoding="ascii",
    )

    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "opencv-python": cv2.__version__,
        "scipy": scipy.__version__,
        "pycolmap": pycolmap.__version__,
        "open3d": open3d_ver,
        "shapely": shapely.__version__,
        "geos": ".".join(map(str, shapely.geos_version)),
    }


def _copy_project_files(repo_root: Path, bundle_dir: Path) -> None:
    # Copy app/ (code + .cu + .ptx + bridge, exclude private .npz / caches)
    app_src = repo_root / "app"
    for f in app_src.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(app_src)
        if "__pycache__" in rel.parts or f.suffix.lower() in (".pyc", ".pyo", ".npz"):
            continue
        dst = bundle_dir / "app" / rel
        if f.suffix.lower() == ".cmd":
            dst.parent.mkdir(parents=True, exist_ok=True)
            txt = f.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n")
            dst.write_bytes(txt.encode("utf-8"))
        else:
            _cp(f, dst)

    # Copy texture_lab/ (Codex Stage 2 & Stage 3 refinement & geometry repair)
    tlab_src = repo_root / "texture_lab"
    if tlab_src.is_dir():
        for f in tlab_src.rglob("*"):
            if not f.is_file():
                continue
            rel = f.relative_to(tlab_src)
            if "__pycache__" in rel.parts or f.suffix.lower() not in (".py", ".md"):
                continue
            _cp(f, bundle_dir / "texture_lab" / rel)

    # Copy docs/
    docs_src = repo_root / "docs"
    if docs_src.is_dir():
        for f in docs_src.rglob("*.md"):
            _cp(f, bundle_dir / "docs" / f.relative_to(docs_src))

    # Copy synthetic video sample generator for offline pure-video test
    samples_py = repo_root / "history" / "00-bench" / "samples.py"
    if samples_py.is_file():
        _cp(samples_py, bundle_dir / "history" / "00-bench" / "samples.py")

    # Copy root docs and requirements
    for name in ("README.md", "requirements.txt"):
        src = repo_root / name
        if src.is_file():
            _cp(src, bundle_dir / name)

    # Copy Windows one-click launchers into bundle root (enforce CRLF for cmd.exe UTF-8)
    launchers_dir = repo_root / "tools" / "launchers"
    if launchers_dir.is_dir():
        for f in sorted(launchers_dir.glob("*.cmd")):
            text = f.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n")
            (bundle_dir / f.name).write_bytes(text.encode("utf-8"))


def _write_sha256_manifest(bundle_dir: Path) -> int:
    targets: list[Path] = []
    for f in sorted(bundle_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(bundle_dir)
        if rel.name in ("SHA256SUMS.txt", "OFFLINE_MANIFEST.json"):
            continue
        top = rel.parts[0]
        if top in ("app", "texture_lab", "docs", "history") or len(rel.parts) == 1:
            targets.append(f)
        elif top == "runtime" and (
            f.suffix.lower() in (".exe", ".dll", ".pyd", "._pth")
            or (f.name == "__init__.py" and "open3d" in rel.parts)
        ):
            targets.append(f)

    lines = []
    for f in targets:
        with f.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lines.append(f"{digest}  {f.relative_to(bundle_dir).as_posix()}")
    (bundle_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _create_zip(bundle_dir: Path, zip_path: Path, top_folder_name: str) -> str:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as zf:
        for f in sorted(bundle_dir.rglob("*")):
            if f.is_file():
                arcname = f"{top_folder_name}/{f.relative_to(bundle_dir).as_posix()}"
                zf.write(f, arcname)
    with zip_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    sha_file = zip_path.with_name(zip_path.name + ".sha256")
    sha_file.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    return digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist") / ZIP_TOP_DIR,
        help="Staging directory for the unpacked offline bundle",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=Path("dist") / f"{BUNDLE_NAME}.zip",
        help="Output ZIP archive path",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Build the unpacked bundle directory only without creating a ZIP",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    bundle_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else (repo_root / args.output_dir)
    ).resolve()
    zip_path = (
        args.zip_path if args.zip_path.is_absolute() else (repo_root / args.zip_path)
    ).resolve()

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    print(f"[1/4] 复制整合版源码 (V3 + Bridge + TextureLab)、预编译 PTX、文档与启动器 -> {bundle_dir}", flush=True)
    _copy_project_files(repo_root, bundle_dir)

    print("[2/4] 打包隔离 Python 3.11 运行库与全部 6 个核心依赖 (含 VC++ Runtime 与 GEOS)...", flush=True)
    versions = _build_runtime(bundle_dir / "runtime")

    runtime_mb = (
        sum(f.stat().st_size for f in (bundle_dir / "runtime").rglob("*") if f.is_file())
        / 1e6
    )
    total_mb = sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file()) / 1e6
    print(f"      运行库大小: {runtime_mb:.1f} MB | 离线包解压总大小: {total_mb:.1f} MB", flush=True)

    print("[3/4] 生成 OFFLINE_MANIFEST.json 与 SHA256SUMS.txt...", flush=True)
    manifest = {
        "bundle_name": BUNDLE_NAME,
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "git_commit": _git_commit(repo_root),
        "platform": "win-amd64",
        "components": [
            "Base V3 CUDA/CPU Local Reconstruction (app/, app/sequence/)",
            "Gemini Plan 1 LoopMap Bridge & Multi-Atlas 4K OBJ (app/bridge/)",
            "Codex Stage 2 Texture Seam/Native Review & Stage 3 Geometry Repair + CPU Fallback (texture_lab/)",
            "Unified Offline Orchestrator (app/integrated.py)",
        ],
        "cuda_ptx_target": "sm_75 (PTX 7.8 / CUDA 11.8+, NVIDIA Driver R520+)",
        "versions": versions,
        "runtime_mb": round(runtime_mb, 2),
        "bundle_unpacked_mb": round(total_mb, 2),
    }
    (bundle_dir / "OFFLINE_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    hashed_count = _write_sha256_manifest(bundle_dir)
    print(f"      已写入 {hashed_count} 条关键文件 SHA-256 记录", flush=True)

    if not args.no_zip:
        print(f"[4/4] 压缩为 Windows 原生免工具可解压的 ZIP -> {zip_path}", flush=True)
        zip_sha = _create_zip(bundle_dir, zip_path, ZIP_TOP_DIR)
        zip_mb = zip_path.stat().st_size / 1e6
        print(f"      ZIP 大小: {zip_mb:.1f} MB | SHA-256: {zip_sha}", flush=True)
    else:
        print("[4/4] 已跳过 ZIP 压缩 (--no-zip)", flush=True)

    print("完成！请使用内置 runtime\\python.exe -B -u app\\env_check.py 验收。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
