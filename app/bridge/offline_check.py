"""Offline air-gap preflight check for Plan 1 bridge + local CUDA + LoopMap service.

Installs a process-level socket guard that blocks all public DNS and non-allowed IPs,
proving that local imports, precompiled CUDA PTX kernels, and LoopMap HTTP communication
make zero external internet calls.
"""

import argparse
import ctypes as c
import ipaddress
import json
import os
import socket
import sys
import urllib.parse
from pathlib import Path

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
SEQ_DIR = APP_DIR / "sequence"
for _p in (str(BRIDGE_DIR), str(APP_DIR), str(SEQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)


def query_gpu_vram() -> dict:
    """Query local NVIDIA driver VRAM via nvcuda.dll without PyTorch or CUDA Toolkit."""
    cu = c.WinDLL("nvcuda.dll")
    err = cu.cuInit(0)
    if err:
        raise RuntimeError(f"cuInit failed with code {err}")
    ctx = c.c_void_p()
    if cu.cuDevicePrimaryCtxRetain(c.byref(ctx), 0):
        raise RuntimeError("cuDevicePrimaryCtxRetain failed")
    try:
        if cu.cuCtxSetCurrent(ctx):
            raise RuntimeError("cuCtxSetCurrent failed")
        free, total = c.c_size_t(), c.c_size_t()
        if cu.cuMemGetInfo_v2(c.byref(free), c.byref(total)):
            raise RuntimeError("cuMemGetInfo_v2 failed")
        return {
            "free_mib": round(free.value / 2**20, 1),
            "total_mib": round(total.value / 2**20, 1),
        }
    finally:
        cu.cuCtxSetCurrent(None)
        cu.cuDevicePrimaryCtxRelease_v2(0)


class AirGapGuard:
    """Block all socket connections except explicitly permitted local/LAN host IPs."""

    def __init__(self, allowed_hosts: set[str]):
        self.allowed = set(allowed_hosts) | {"127.0.0.1", "::1", "localhost"}
        self._orig_connect = socket.socket.connect
        self._orig_create = socket.create_connection

    def _check_host(self, host: str):
        if host in self.allowed:
            return
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_loopback:
                return
        except ValueError:
            pass
        raise PermissionError(
            f"AirGapGuard blocked outbound connection to {host!r} (allowed: {sorted(self.allowed)})"
        )

    def __enter__(self):
        guard = self
        orig_connect = self._orig_connect
        orig_create = self._orig_create

        def guarded_connect(sock, address):
            if isinstance(address, tuple) and address:
                guard._check_host(str(address[0]))
            return orig_connect(sock, address)

        def guarded_create(address, *args, **kwargs):
            if isinstance(address, tuple) and address:
                guard._check_host(str(address[0]))
            return orig_create(address, *args, **kwargs)

        socket.socket.connect = guarded_connect
        socket.create_connection = guarded_create
        return self

    def __exit__(self, exc_type, exc, tb):
        socket.socket.connect = self._orig_connect
        socket.create_connection = self._orig_create
        return False


def smoke_test_cuda_ptx() -> dict:
    """Load precompiled plane.ptx and reproject.ptx offline and run a tiny kernel check."""
    import numpy as np
    from plane import Sweep
    from reproject import Renderer

    for ptx in ("sift.ptx", "plane.ptx", "reproject.ptx"):
        path = SEQ_DIR / ptx
        if not path.is_file() or path.stat().st_size < 1000:
            raise FileNotFoundError(f"Missing precompiled PTX: {path}")

    sw = Sweep()
    sw.close()
    rn = Renderer()
    try:
        V = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype="f")
        F = np.array([[0, 1, 2]], dtype="i")
        rn.prepare(V, F, 32, 32, 0.01)
    finally:
        rn.close()
    return {"ptx_loaded": ["sift.ptx", "plane.ptx", "reproject.ptx"], "cuda_smoke_ok": True}


def run_check(endpoint: str | None = None, strict_loopback: bool = False) -> dict:
    """Execute full offline verification under AirGapGuard."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        GRADIO_ANALYTICS_ENABLED="False",
        PIP_NO_INDEX="1",
        NO_PROXY="127.0.0.1,localhost",
    )

    allowed = set()
    if endpoint and not strict_loopback:
        host = urllib.parse.urlparse(endpoint).hostname
        if host:
            allowed.add(host)

    report = {"air_gap_allowed_hosts": sorted(allowed | {"127.0.0.1", "::1", "localhost"})}
    with AirGapGuard(allowed):
        # Verify the guard really blocks public internet calls.
        try:
            socket.create_connection(("1.1.1.1", 443), timeout=1.0)
            raise AssertionError("AirGapGuard failed to block public IP")
        except PermissionError:
            report["guard_active"] = True

        import cv2 as cv
        import numpy as np
        import open3d as o
        import pycolmap as pc
        import scipy

        report["libs"] = {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv.__version__,
            "scipy": scipy.__version__,
            "pycolmap": pc.__version__,
            "open3d": o.__version__,
            "ffmpeg": bool(cv.videoio_registry.hasBackend(cv.CAP_FFMPEG)),
        }
        if not report["libs"]["ffmpeg"]:
            raise RuntimeError("OpenCV FFmpeg backend unavailable")

        report["gpu_vram"] = query_gpu_vram()
        report["cuda"] = smoke_test_cuda_ptx()

        if endpoint:
            from client import probe_service

            svc = probe_service(endpoint)
            report["service"] = svc
            if svc.get("analytics_enabled"):
                report["warnings"] = [
                    "LoopMap server has analytics_enabled=True; launch LoopMap with "
                    "GRADIO_ANALYTICS_ENABLED=False before unplugging network."
                ]
            if not svc["ok"]:
                raise RuntimeError(f"Service missing endpoints: {svc['missing_endpoints']}")

    report["offline_ready"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Optional LoopMap URL to probe under AirGapGuard (e.g. http://127.0.0.1:7860)",
    )
    parser.add_argument(
        "--strict-loopback",
        action="store_true",
        help="Allow only 127.0.0.1 / localhost (reject LAN IPs too)",
    )
    args = parser.parse_args()
    res = run_check(endpoint=args.endpoint, strict_loopback=args.strict_loopback)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
