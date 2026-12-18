import ctypes as c
import os
import sys
from pathlib import Path

lib = Path(sys.argv[1]).resolve()
os.environ["PATH"] = str(lib.parent) + os.pathsep + os.environ["PATH"]
with os.add_dll_directory(str(lib.parent)):
    nv = c.WinDLL(str(lib))
    for stem in ["sift", "plane", "reproject"]:
        base = Path(__file__).with_name(stem)
        p = c.c_void_p()
        src = base.with_suffix(".cu").read_bytes()

        def check(e):
            if e:
                raise RuntimeError(e)

        check(
            nv.nvrtcCreateProgram(
                c.byref(p),
                src,
                base.with_suffix(".cu").name.encode("ascii"),
                0,
                None,
                None,
            )
        )
        args = (c.c_char_p * 2)(b"--gpu-architecture=compute_75", b"--std=c++14")
        err = nv.nvrtcCompileProgram(p, 2, args)
        n = c.c_size_t()
        nv.nvrtcGetProgramLogSize(p, c.byref(n))
        log = c.create_string_buffer(n.value)
        nv.nvrtcGetProgramLog(p, log)
        print(log.value.decode(errors="replace"))
        check(err)
        check(nv.nvrtcGetPTXSize(p, c.byref(n)))
        output = c.create_string_buffer(n.value)
        check(nv.nvrtcGetPTX(p, output))
        base.with_suffix(".ptx").write_bytes(output.value)
        print("PTX", n.value)
        nv.nvrtcDestroyProgram(c.byref(p))
