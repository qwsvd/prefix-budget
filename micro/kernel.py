"""Compile CUDA with NVRTC and launch on the current PyTorch stream."""

import ctypes as c
import os
from pathlib import Path

import torch

Pointer = c.c_void_p


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver or NVRTC returned {status}")


def compiler():
    root = Path(torch.__file__).parent
    if os.name == "nt":
        for path in (root / "lib").glob("nvrtc64_*.dll"):
            if ".alt." not in path.name:
                return c.CDLL(str(path))
        raise RuntimeError("Expected bundled NVRTC in torch/lib")
    for path in (root.parent / "nvidia").glob("*/lib/libnvrtc.so*"):
        return c.CDLL(str(path))
    return c.CDLL("libnvrtc.so")


def compile_ptx():
    lib = compiler()
    source = Path(__file__).with_name("paged.cu").read_bytes()
    major, minor = torch.cuda.get_device_capability()
    option = f"--gpu-architecture=compute_{major}{minor}".encode()
    program = Pointer()
    check(lib.nvrtcCreateProgram(c.byref(program), source, b"paged.cu", 0, None, None))
    try:
        status = lib.nvrtcCompileProgram(program, 1, (c.c_char_p * 1)(option))
        size = c.c_size_t()
        if status:
            lib.nvrtcGetProgramLogSize(program, c.byref(size))
            log = c.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())
        check(lib.nvrtcGetPTXSize(program, c.byref(size)))
        ptx = c.create_string_buffer(size.value)
        check(lib.nvrtcGetPTX(program, ptx))
        return ptx
    finally:
        lib.nvrtcDestroyProgram(c.byref(program))


from functools import lru_cache


@lru_cache(maxsize=8)
def kernel_for_device(device_index):
    with torch.cuda.device(device_index):
        return Kernel()


class Kernel:
    def __init__(self):
        torch.cuda.current_stream()
        self.driver = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self.module = Pointer()
        self.function = Pointer()
        check(self.driver.cuModuleLoadData(c.byref(self.module), compile_ptx()))
        check(
            self.driver.cuModuleGetFunction(
                c.byref(self.function), self.module, b"attention"
            )
        )

        self.append_function = Pointer()
        check(
            self.driver.cuModuleGetFunction(
                c.byref(self.append_function), self.module, b"append_attention"
            )
        )

        self.parallel_function = Pointer()
        check(
            self.driver.cuModuleGetFunction(
                c.byref(self.parallel_function), self.module, b"parallel_attention"
            )
        )

        self.tiled_function = Pointer()
        check(
            self.driver.cuModuleGetFunction(
                c.byref(self.tiled_function), self.module, b"tiled_attention"
            )
        )

    def __call__(
        self, q, table, positions, layer, groups, kv=None, parallel=False, tiled=False
    ):
        q = q.contiguous()
        batch, heads, dim = q.shape
        out = torch.empty_like(q)
        args = [Pointer(x.data_ptr()) for x in (q, table, positions, out)]
        args.extend(c.c_int(x) for x in (layer, heads, groups, dim, table.shape[1]))
        function = self.function
        if kv is not None:
            key, value = (t.contiguous() for t in kv)
            args.extend([Pointer(key.data_ptr()), Pointer(value.data_ptr())])
            function = self.parallel_function if parallel else self.append_function
            if tiled:
                function = self.tiled_function
        pointers = (Pointer * len(args))(*(c.addressof(x) for x in args))
        stream = Pointer(torch.cuda.current_stream().cuda_stream)
        check(
            self.driver.cuLaunchKernel(
                function, batch * heads, 1, 1, 128, 1, 1, 0, stream, pointers, None
            )
        )
        return out.unsqueeze(2)
