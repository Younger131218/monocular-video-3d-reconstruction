"""Reproject a textured mesh through the original cameras using the CUDA driver."""

import ctypes as c
from pathlib import Path

import cv2 as cv
import numpy as np
from gpu_match import I, Matcher, P
from sfm import read

Float = c.c_float


def projection_matrix(pose):
    """Encode Bridge's rectangular pinhole pixels for the single-focal PTX kernel."""
    T = np.array(pose["T"][:3], "f")
    k = pose["K"]
    if k[0][0] != k[1][1] and not any(pose["D"]):
        # project() uses fx for both rows. Scale y and its translation, never z.
        T[1] *= k[1][1] / k[0][0]
    return T


class Renderer(Matcher):
    def __init__(self):
        self.cu = c.WinDLL("nvcuda.dll")
        self.call("cuInit", 0)
        self.ctx = P()
        self.call("cuDevicePrimaryCtxRetain", c.byref(self.ctx), 0)
        self.call("cuCtxSetCurrent", self.ctx)
        self.mod = P()
        self.alloc = []
        self.call(
            "cuModuleLoadData",
            c.byref(self.mod),
            Path(__file__).with_name("reproject.ptx").read_bytes(),
        )
        for name in ("project", "raster", "evidence", "tally", "blend", "finish"):
            fun = P()
            self.call("cuModuleGetFunction", c.byref(fun), self.mod, name.encode())
            setattr(self, name, fun)

    def put(self, p, arr):
        a = np.ascontiguousarray(arr)
        self.call("cuMemcpyHtoD_v2", p, P(a.ctypes.data), c.c_size_t(a.nbytes))

    def transfer(self, a):
        p = self.mem(a.nbytes)
        self.put(p, a)
        return p

    def fill(self, p, n, value=0):
        self.call("cuMemsetD8_v2", p, I(value), c.c_size_t(n))

    def linear(self, func, n, *args):
        self.launch(func, ((n + 255) // 256, 1), (256, 1), *args)

    def prepare(self, V, F, h, w, cell):
        self.cell = Float(float(cell))
        self.nv, self.nf = len(V), len(F)
        self.v = self.transfer(V.astype("f", copy=False))
        self.tri = self.transfer(F.astype("i", copy=False))
        self.pos = self.mem(self.nv * 12)
        self.cal = self.mem(16 * 4)
        self.pixels = self.mem(h * w * 8)
        self.depth = self.mem(h * w * 4)
        self.capacity = h * w

    def project_view(self, pose, depth, h, w):
        if h * w > self.capacity or depth.size > self.capacity:
            raise ValueError("Camera dimensions changed")
        k = pose["K"]
        T = projection_matrix(pose)
        scale = h / (2 * depth.shape[0])
        cam = np.array(
            [
                *T.ravel(),
                k[0][0] * scale,
                (k[0][2] + 0.5) * scale - 0.5,
                (k[1][2] + 0.5) * scale - 0.5,
                pose["D"][0],
            ],
            "f",
        )
        self.put(self.cal, cam)
        self.put(self.depth, depth.astype("f", copy=False))
        self.fill(self.pixels, h * w * 8, 255)
        self.linear(self.project, self.nv, self.v, self.cal, self.pos, I(self.nv))
        self.linear(
            self.raster,
            self.nf,
            self.pos,
            self.tri,
            self.pixels,
            I(w),
            I(h),
            I(self.nf),
        )

    def votes(self, V, F, poses, dep, good, cell):
        h, w = dep.shape[1:]
        self.prepare(V, F, h, w, cell)
        votes = self.mem(len(F) * 16)
        total = self.mem(len(F) * 32)
        self.fill(total, len(F) * 32)
        for i in good:
            self.project_view(poses[i], dep[i], h, w)
            self.fill(votes, len(F) * 16)
            self.linear(
                self.evidence,
                w * h,
                self.pixels,
                self.depth,
                votes,
                I(w * h),
                self.cell,
            )
            self.linear(self.tally, len(F), votes, total, I(len(F)))
        return self.get(total, len(F) * 8).view("f").reshape(-1, 8)

    def adjust(self, root, V, F, tex, canvas, poses, dep, good, cell, strength):
        dh, dw = dep.shape[1:]
        h, w = 2 * dh, 2 * dw
        self.prepare(V, F, h, w, cell)
        if canvas.shape != (4096, 4096, 3) or canvas.dtype != np.uint8:
            raise ValueError("Unexpected photo atlas shape")
        nf = len(F)
        if tex.shape != (nf, 3, 2):
            raise ValueError("Missing face UVs")
        atlas = self.transfer(canvas)
        buf = self.mem(h * w * 3)
        st = self.transfer(tex.astype("f", copy=False))
        correction = self.mem(4096 * 4096 * 16)
        back = self.mem(len(V) * 16)
        self.fill(correction, 4096 * 4096 * 16)
        self.fill(back, len(V) * 16)
        for i in good:
            frame = read(root / "images" / poses[i]["name"])
            if frame.shape[:2] != (h, w):
                frame = cv.resize(frame, (w, h), interpolation=cv.INTER_LINEAR)
            self.project_view(poses[i], dep[i], h, w)
            self.put(buf, frame)
            self.linear(
                self.blend,
                h * w,
                self.pixels,
                self.pos,
                self.tri,
                st,
                self.cal,
                buf,
                atlas,
                self.depth,
                correction,
                back,
                I(w),
                I(h),
                I(dw),
                I(dh),
                self.cell,
            )
        self.linear(
            self.finish, 4096 * 4096, correction, atlas, I(4096 * 4096), Float(strength)
        )
        image = self.get(atlas, canvas.size // 4).view("B").reshape(canvas.shape)
        bake = self.get(back, len(V) * 4).view("f").reshape(-1, 4)
        return image, bake


def _geometry_votes(V, F, poses, dep, good, cell):
    gpu = Renderer()
    try:
        return gpu.votes(V, F, poses, dep, good, cell)
    finally:
        gpu.close()


def _near_occluders(stats):
    """Large near-camera faces whose visible pixels mostly contradict the surface."""
    hits, ok, conflict, near, _, _, bad_cams, peak = stats.T
    return (
        (peak > 80)
        & (near > 0.2 * hits)
        & (conflict > 0.5 * hits)
        & (conflict > 2 * ok)
        & (bad_cams >= 1)
    )


def clean_geometry(V, F, poses, dep, good, cell, *, check_hidden=False):
    stats = _geometry_votes(V, F, poses, dep, good, cell)
    hits, ok, conflict, near, views, valid_cams, bad_cams, peak = stats.T
    # Free space seen through a near triangle in independent images.
    reject = (
        (bad_cams >= 2)
        & (conflict > 2.2 * ok)
        & (conflict > 0.28 * hits)
        & (bad_cams > valid_cams)
        & (peak > 32)
    )
    reject |= (
        (bad_cams >= 2) & (near > 0.22 * hits) & (conflict > 1.3 * ok) & (peak > 120)
    )
    # A triangle filling a large part of one view while several views look through it is usually a near-camera artifact.
    reject |= (
        (peak > 640)
        & (conflict > 0.12 * hits)
        & (conflict > 1.3 * ok)
        & (bad_cams >= 1)
        & (near > 0.12 * hits)
    )
    if check_hidden:
        reject |= _near_occluders(stats)
        # A removed foreground layer may have completely hidden the next one.
        # Bound the extra work, and never repeat general hole/edge rejection.
        if np.any(reject & (near > 0) & (peak > 80)):
            for _ in range(4):
                active = np.flatnonzero(~reject)
                if not len(active):
                    break
                veto = _near_occluders(_geometry_votes(V, F[active], poses, dep, good, cell))
                if not np.any(veto):
                    break
                reject[active[veto]] = True
    return ~reject


def refine_colors(root, V, F, tex, canvas, C, poses, dep, good, cell, strength=0.74):
    gpu = Renderer()
    try:
        photo, backup = gpu.adjust(
            root, V, F, tex, canvas, poses, dep, good, cell, strength
        )
    finally:
        gpu.close()
    wt = backup[:, 0:1]
    rgb = backup[:, 1:] * 1 / 255
    mix = np.clip((rgb - C * wt) / (0.7 + wt), -0.20, 0.20)
    return photo, np.clip(C + strength * mix, 0, 1)
