"""Optional PyTorch inference operator. CPU execution uses the emitted code object."""

from functools import cache

import torch
from torch import Tensor
from torch.nn.functional import pad

from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.gemm_v5_tiled import GemmV5Config, build_gemm_v5_tiled, gemm_v5_grid
from mica import compile
from mica.emu import emulate_co
from mica.runtime import HipModule, pack_kernargs

_FP8_TARGETS = {torch.float8_e4m3fnuz: "gfx942", torch.float8_e4m3fn: "gfx950"}

_V5_CONFIGS = {
    "v5_fp8": lambda arch: GemmV5Config(tile_m=64, tile_n=64, input_dtype="fp8", target=arch),
    "v5_32": lambda arch: GemmV5Config(tile_m=32, tile_n=128, tile_k=64, waves_m=2, waves_n=2, target=arch),
    "v5_64": lambda arch: GemmV5Config(tile_m=64, tile_n=128, tile_k=64, waves_m=2, waves_n=2, target=arch),
    "v5": lambda arch: GemmV5Config(tile_m=128, tile_n=128, tile_k=64, waves_m=2, waves_n=2, target=arch),
}

BUILDERS = {
    "decode": build_decode_gemv,
    "decode_bf16": lambda **kw: build_decode_gemv(dtype="bf16", **kw),
    "v1": build_gemm_v1_naive,
    "v2": build_gemm_v2_lds_mfma,
    "v3": build_gemm_v3_swizzle_db,
    "plain": lambda **kw: build_gemm_v3_swizzle_db(swizzle=False, **kw),
    **{k: (lambda *, _mk=mk, target="gfx942": build_gemm_v5_tiled(_mk(target))) for k, mk in _V5_CONFIGS.items()},
}


@cache
def binary(kind, arch):
    definition = BUILDERS[kind](target=arch)
    kernel = compile(definition)
    return kernel.emit_co(), kernel.name, definition.wgsize, definition.build_ir()["args"]


@cache
def module(kind, arch, device):
    image, name, wg, _ = binary(kind, arch)
    return HipModule(image, name, wg)


def _check_contract(x: Tensor, w: Tensor, kind: str) -> None:
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("expected nonempty [M,K] and [N,K]")
    if x.device != w.device or x.dtype != w.dtype or x.requires_grad or w.requires_grad:
        raise ValueError("inference tensors must share device and dtype")
    if kind == "v5_fp8":
        if x.dtype not in _FP8_TARGETS:
            raise ValueError("v5_fp8 requires E4M3 inputs")
    elif kind not in ("auto", *BUILDERS) or x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected a known kernel and FP32 or BF16 tensors")
    elif kind == "decode_bf16" and x.dtype != torch.bfloat16:
        raise ValueError("decode_bf16 requires BF16 inputs")
    elif kind not in ("auto", "decode", "v1") and x.dtype != torch.bfloat16:
        raise ValueError("MFMA kernels require BF16 inputs")
    torch._check(x.shape[1] == w.shape[1], lambda: "expected nonempty [M,K] and [N,K]")
    torch._check(x.shape[0] >= 1, lambda: "expected nonempty [M,K] and [N,K]")
    torch._check(x.shape[1] >= 1, lambda: "expected nonempty [M,K] and [N,K]")
    torch._check(w.shape[0] >= 1, lambda: "expected nonempty [M,K] and [N,K]")


def select(x, w, kind):
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1] or min(*x.shape, w.shape[0]) < 1:
        raise ValueError("expected nonempty [M,K] and [N,K]")
    _check_contract(x, w, kind)
    if kind == "auto":
        if x.shape[0] <= 16:
            kind = "decode"
        elif x.dtype == torch.float32:
            kind = "v1"
        else:
            kind = "v2" if x.shape[0] <= 64 else "v3"
    return "decode_bf16" if kind == "decode" and x.dtype == torch.bfloat16 else kind


def prepare(x, w, kind):
    m, k = x.shape
    n = w.shape[0]
    if kind == "decode_bf16":
        grid = decode_grid(m, n, k, dtype="bf16")
        scalars = (n, k * 2)
        a, b = x.resolve_neg(), w.resolve_neg()
    elif kind in ("decode", "v1"):
        grid = (decode_grid if kind == "decode" else gemm_grid)(m, n, k)
        scalars = (n, k * 4) if kind == "decode" else (m, n, k, k * 4, n * 4)
        a, b = x.float(), (w if kind == "decode" else w.T).float()
    elif kind in _V5_CONFIGS:
        cfg = _V5_CONFIGS[kind]("gfx942")
        m, n, k = m + (-m) % cfg.tile_m, n + (-n) % cfg.tile_n, k + (-k) % cfg.tile_k
        grid = gemm_v5_grid(m, n, k, cfg)
        steps = k // cfg.tile_k
        scalars = (m, n, steps, steps * cfg.row_bytes)
        if kind == "v5_fp8":
            x, w = x.view(torch.uint8), w.view(torch.uint8)

        def expand(t, rows):
            return t if t.shape == (rows, k) else pad(t, (0, k - t.shape[1], 0, rows - t.shape[0]))

        a, b = expand(x, m), expand(w, n)
    else:
        tile, step = (64, 32) if kind == "v2" else (128, 128)
        m, n, k = m + (-m) % tile, n + (-n) % tile, k + (-k) % step
        grid = (gemm_v2_grid if kind == "v2" else gemm_v3_grid)(m, n, k)
        scalars = (m, n, k // step, k * 2)

        def expand(t, rows):
            return t if t.shape == (rows, k) else pad(t, (0, k - t.shape[1], 0, rows - t.shape[0]))

        a, b = expand(x, m), expand(w, n)
    out = x.new_empty((m, n), dtype=torch.float32)
    return grid, (a.contiguous(), b.contiguous(), out), scalars


@torch.library.custom_op("mica::linear", mutates_args=(), device_types=("cpu", "cuda"))
def linear(x: Tensor, w: Tensor, kind: str = "auto") -> Tensor:
    """Return FP32 x @ w.T. Decode reads BF16 inputs directly and accumulates in FP32."""
    kind = select(x, w, kind)
    grid, tensors, scalars = prepare(x, w, kind)
    out = tensors[-1]
    if x.is_cuda:
        if not torch.version.hip:
            raise RuntimeError("ROCm PyTorch is required")
        with torch.cuda.device(x.device):
            arch = torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
            if kind == "v5_fp8" and arch != _FP8_TARGETS[x.dtype]:
                raise ValueError(f"{x.dtype} encoding does not match {arch}")
            specs = binary(kind, arch)[3]
            values = dict(zip((s["name"] for s in specs), (*tensors, *scalars), strict=True))
            stream = torch.cuda.current_stream()
            module(kind, arch, x.device).launch(grid, pack_kernargs(specs, values), stream=stream.cuda_stream)
    else:
        import numpy as np

        image, name, _, _ = binary(kind, _FP8_TARGETS.get(x.dtype, "gfx942"))
        arrays = [t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy() for t in tensors]
        # The emulator cannot map partially overlapping views. Copy the
        # smaller read-only input when a batch is a slice of its own weights.
        a, b = arrays[:2]
        if np.shares_memory(a, b) and (a.ctypes.data, a.nbytes) != (b.ctypes.data, b.nbytes):
            i = 0 if a.nbytes <= b.nbytes else 1
            arrays[i] = arrays[i].copy()
        emulate_co(image, symbol=name, grid=grid, args=(*arrays, *scalars))
    return out[: x.shape[0], : w.shape[0]].contiguous()


@linear.register_fake
def fake_linear(x, w, kind="auto"):
    _check_contract(x, w, kind)
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32)
