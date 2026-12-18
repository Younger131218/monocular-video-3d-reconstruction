"""Local CUDA SIFT matcher. Python, numpy, CUDA driver, and a precompiled PTX module."""

import ctypes as c
from pathlib import Path

import numpy as np

P = c.c_void_p
I = c.c_int


class Matcher:
    def call(self, fn, *args):
        err = getattr(self.cu, fn)(*args)
        if err:
            s = c.c_char_p()
            self.cu.cuGetErrorName(err, c.byref(s))
            raise RuntimeError((fn, err, s.value))

    def __init__(self, limit=10000):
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
            Path(__file__).with_name("sift.ptx").read_bytes(),
        )
        self.score = P()
        self.top = P()
        self.call("cuModuleGetFunction", c.byref(self.score), self.mod, b"score")
        self.call("cuModuleGetFunction", c.byref(self.top), self.mod, b"top2")
        self.cap = limit
        size = limit * ((limit + 63) // 64) * 3 * 4
        self.R = self.mem(size)
        self.S = self.mem(size)
        self.F = self.mem(limit * 4)
        self.G = self.mem(limit * 4)

    def mem(self, n):
        data = P()
        self.call("cuMemAlloc_v2", c.byref(data), c.c_size_t(n))
        self.alloc.append(data)
        return data

    def upload(self, x):
        assert (
            x.dtype == np.uint8
            and x.flags.c_contiguous
            and x.shape[1] == 128
            and 0 < len(x) <= self.cap
        )
        p = self.mem(x.nbytes)
        self.call("cuMemcpyHtoD_v2", p, P(x.ctypes.data), c.c_size_t(x.nbytes))
        return p, len(x)

    def launch(self, fun, grid, block, *args):
        argv = (P * len(args))(*[c.addressof(a) for a in args])
        self.call("cuLaunchKernel", fun, *grid, 1, *block, 1, 0, None, argv, None)

    def get(self, p, n):
        a = np.empty(n, "i")
        self.call("cuMemcpyDtoH_v2", P(a.ctypes.data), p, c.c_size_t(a.nbytes))
        return a

    def match(self, aa, bb):
        A, n = aa
        B, m = bb
        na = (n + 63) // 64
        nb = (m + 63) // 64
        self.launch(self.score, (na, nb), (16, 16), A, B, I(n), I(m), self.R, self.S)
        self.launch(
            self.top, ((n + 255) // 256, 1), (256, 1), self.R, I(n), I(nb), self.F
        )
        self.launch(
            self.top, ((m + 255) // 256, 1), (256, 1), self.S, I(m), I(na), self.G
        )
        ab = self.get(self.F, n)
        ba = self.get(self.G, m)
        i = np.flatnonzero((ab >= 0) & (ba[ab] == np.arange(n)))
        return np.column_stack([i, ab[i]]).astype(np.uint32)

    def close(self):
        for p in self.alloc:
            self.call("cuMemFree_v2", p)
        self.call("cuModuleUnload", self.mod)
        self.call("cuCtxSetCurrent", None)
        self.call("cuDevicePrimaryCtxRelease_v2", 0)
