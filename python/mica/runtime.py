"""Lightweight ROCm / HIP ctypes runtime for launching compiled `.co` kernels on AMD GPUs.

Loads `libamdhip64.so` dynamically only when `.launch()` or `.time_ms()` is invoked on a
ROCm host, keeping offline compilation, auditing, and testing completely free of GPU
runtime dependencies.
"""

from __future__ import annotations

import ctypes
import struct
from typing import Any

from mica.compiler import CompiledKernel


class HipRuntimeError(RuntimeError):
    """Raised when a HIP runtime call fails or ROCm is unavailable on this host."""


class HipModule:
    """Loaded AMDGPU `.co` code object ready to launch via `libamdhip64`."""

    def __init__(self, co_bytes: bytes, kernel_name: str, wgsize: int) -> None:
        self._hip = _load_hip()
        self.kernel_name = kernel_name
        self.wgsize = wgsize
        self._mod = ctypes.c_void_p()
        self._func = ctypes.c_void_p()
        _check(self._hip.hipModuleLoadData(ctypes.byref(self._mod), co_bytes), "hipModuleLoadData")
        _check(
            self._hip.hipModuleGetFunction(
                ctypes.byref(self._func), self._mod, kernel_name.encode("utf-8")
            ),
            "hipModuleGetFunction",
        )

    @classmethod
    def from_compiled(cls, kernel: CompiledKernel, *, native: bool = False) -> HipModule:
        """Load an LLVM-linked image by default. Native emission is experimental."""
        image = kernel.emit_co() if native else kernel.emit_llvm()
        return cls(image, kernel.name, int(kernel.manifest["wgsize"]))

    def launch(
        self,
        grid: tuple[int, int, int],
        kernarg_bytes: bytes,
        *,
        lds_bytes: int = 0,
        stream: int = 0,
    ) -> None:
        """Launches the loaded kernel with an explicit packed kernarg buffer."""
        buf = ctypes.create_string_buffer(kernarg_bytes)
        size = ctypes.c_size_t(len(kernarg_bytes))
        # HIP_LAUNCH_PARAM_BUFFER_POINTER = 1, SIZE = 2, END = 3
        extra = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(1),
            ctypes.cast(buf, ctypes.c_void_p),
            ctypes.c_void_p(2),
            ctypes.cast(ctypes.byref(size), ctypes.c_void_p),
            ctypes.c_void_p(3),
        )
        gx, gy, gz = grid
        _check(
            self._hip.hipModuleLaunchKernel(
                self._func,
                ctypes.c_uint(gx),
                ctypes.c_uint(gy),
                ctypes.c_uint(gz),
                ctypes.c_uint(self.wgsize),
                ctypes.c_uint(1),
                ctypes.c_uint(1),
                ctypes.c_uint(lds_bytes),
                ctypes.c_void_p(stream),
                None,
                extra,
            ),
            "hipModuleLaunchKernel",
        )

    def time_ms(
        self,
        grid: tuple[int, int, int],
        kernarg_bytes: bytes,
        *,
        lds_bytes: int = 0,
        warmup: int = 25,
        iters: int = 60,
    ) -> float:
        """Measures per-launch GPU execution time in milliseconds using HIP events."""
        for _ in range(warmup):
            self.launch(grid, kernarg_bytes, lds_bytes=lds_bytes)
        _check(self._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")

        ev_start = ctypes.c_void_p()
        ev_stop = ctypes.c_void_p()
        _check(self._hip.hipEventCreate(ctypes.byref(ev_start)), "hipEventCreate")
        _check(self._hip.hipEventCreate(ctypes.byref(ev_stop)), "hipEventCreate")
        _check(self._hip.hipEventRecord(ev_start, None), "hipEventRecord")
        for _ in range(iters):
            self.launch(grid, kernarg_bytes, lds_bytes=lds_bytes)
        _check(self._hip.hipEventRecord(ev_stop, None), "hipEventRecord")
        _check(self._hip.hipEventSynchronize(ev_stop), "hipEventSynchronize")

        ms = ctypes.c_float(0.0)
        _check(self._hip.hipEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop), "hipEventElapsedTime")
        self._hip.hipEventDestroy(ev_start)
        self._hip.hipEventDestroy(ev_stop)
        return float(ms.value) / float(iters)


def pack_kernargs(arg_specs: list[dict[str, Any]], values: dict[str, Any]) -> bytes:
    """Packs Python scalars and PyTorch CUDA tensor data pointers into an AMDHSA kernarg buffer."""
    if not arg_specs:
        return b""
    total = ((max(a["offset"] + a["size"] for a in arg_specs) + 7) // 8) * 8
    buf = bytearray(total)
    for spec in arg_specs:
        name = spec["name"]
        if name not in values:
            raise KeyError(f"missing kernel argument '{name}'")
        val = values[name]
        if hasattr(val, "data_ptr"):
            val = int(val.data_ptr())
        off = int(spec["offset"])
        sz = int(spec["size"])
        if sz == 8:
            struct.pack_into("<Q", buf, off, int(val))
        elif sz == 4:
            if isinstance(val, float):
                struct.pack_into("<f", buf, off, val)
            else:
                struct.pack_into("<I", buf, off, int(val) & 0xFFFFFFFF)
        else:
            raise ValueError(f"unsupported arg size {sz} for '{name}'")
    return bytes(buf)


def _load_hip() -> ctypes.CDLL:
    for lib_name in ("libamdhip64.so", "amdhip64.dll"):
        try:
            return ctypes.CDLL(lib_name)
        except OSError:
            continue
    raise HipRuntimeError(
        "ROCm HIP runtime (libamdhip64.so) not found on this host; "
        "offline compilation, layout proofs, and static auditing work without a GPU."
    )


def _check(status: int, fn_name: str) -> None:
    if status != 0:
        raise HipRuntimeError(f"{fn_name} failed with hipError_t={status}")
