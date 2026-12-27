"""Optional PyTorch inference operator. CPU execution uses the emitted code object."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache

import torch
from torch import Tensor
from torch.nn.functional import pad

from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.gemm_v5_tiled import (
    GEMM_V5_PRESETS, GemmV5Config, build_gemm_v5_splitk_reduce, build_gemm_v5_tiled,
    gemm_v5_grid, gemm_v5_reduce_grid,
)
from mica import compile, optimize_binary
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
    "decode_bf16x2": lambda **kw: build_decode_gemv(dtype="bf16x2", **kw),
    "decode_bf16": lambda **kw: build_decode_gemv(dtype="bf16", **kw),
    "v1": build_gemm_v1_naive,
    "v2": build_gemm_v2_lds_mfma,
    "v3": build_gemm_v3_swizzle_db,
    "plain": lambda **kw: build_gemm_v3_swizzle_db(swizzle=False, **kw),
    **{k: (lambda *, _mk=mk, target="gfx942": build_gemm_v5_tiled(_mk(target))) for k, mk in _V5_CONFIGS.items()},
}


@dataclass(frozen=True)
class _Plan:
    cfg: GemmV5Config
    optimized: bool


_plans = ContextVar("mica_gemm_plans", default={})


@contextmanager
def use_gemm_dispatch(table, *, max_workspace_bytes=64 << 20):
    """Apply exact BF16 to FP32 v5 choices to auto calls in this context."""
    target = table["target"]
    if target not in ("gfx942", "gfx950") or table["epilogue"] != "none" or table["out_dtype"] != "fp32":
        raise ValueError("expected a BF16 to FP32 dispatch table without an epilogue")
    if type(max_workspace_bytes) is not int or max_workspace_bytes < 0 or type(table["optimized"]) is not bool:
        raise ValueError("invalid workspace budget or optimization flag")
    backend = table.get("measured_on")
    if backend not in (None, "cpu", "cuda"):
        raise ValueError("invalid timing backend")
    plans = {}
    for shape, row in table["shapes"].items():
        m, n, k = map(int, shape.split("x"))
        if row.get("kind") == "decode_bf16x2":
            decode_grid(m, n, k, dtype="bf16x2")
            plans[m, n, k] = (target, backend, "decode_bf16x2")
            continue
        preset = GEMM_V5_PRESETS.get(row["preset"])
        sk = row["split_k"]
        if preset is None or preset.target != target or preset.input_dtype != "bf16" or sk not in (1, 2, 4):
            raise ValueError("invalid GEMM dispatch preset or split")
        cfg = replace(preset, split_k=sk)
        # Recompute launch geometry and byte counts even for imported tables.
        gemm_v5_grid(m, n, k, cfg)
        if sk > 1:
            gemm_v5_reduce_grid(m, n, split_k=sk)
            if m * n * sk * 4 > max_workspace_bytes:
                continue
        plans[m, n, k] = (target, backend, _Plan(cfg, table["optimized"]))
    token = _plans.set(plans)
    try:
        yield
    finally:
        _plans.reset(token)


@cache
def binary(kind, arch):
    if isinstance(kind, _Plan):
        definition = build_gemm_v5_tiled(kind.cfg)
    elif kind == "splitk_reduce":
        definition = build_gemm_v5_splitk_reduce(target=arch)
    else:
        definition = BUILDERS[kind](target=arch)
    kernel = compile(definition)
    image = kernel.emit_co()
    if isinstance(kind, _Plan) and kind.optimized:
        image = optimize_binary(image).rebuilt
    return image, kernel.name, definition.wgsize, definition.build_ir()["args"]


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
    elif kind in ("decode_bf16", "decode_bf16x2") and x.dtype != torch.bfloat16:
        raise ValueError(f"{kind} requires BF16 inputs")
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
        if x.dtype == torch.bfloat16 and _plans.get():
            plan = _plans.get().get((x.shape[0], w.shape[0], x.shape[1]))
            if plan is not None:
                target, backend, choice = plan
                if backend in (None, x.device.type) and (not x.is_cuda or _arch(x) == target):
                    return choice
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
    if kind in ("decode_bf16", "decode_bf16x2"):
        grid = decode_grid(m, n, k, dtype=kind.removeprefix("decode_"))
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


def _arch(x):
    if x.is_cuda:
        if not torch.version.hip:
            raise RuntimeError("ROCm PyTorch is required")
        return torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
    return _FP8_TARGETS.get(x.dtype, "gfx942")


def _launch(kind, arch, grid, tensors, scalars):
    device = tensors[0].device
    if device.type == "cuda":
        with torch.cuda.device(device):
            specs = binary(kind, arch)[3]
            values = dict(zip((s["name"] for s in specs), (*tensors, *scalars), strict=True))
            stream = torch.cuda.current_stream()
            module(kind, arch, device).launch(grid, pack_kernargs(specs, values), stream=stream.cuda_stream)
    else:
        import numpy as np

        image, name, _, _ = binary(kind, arch)
        arrays = [t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy() for t in tensors]
        # The emulator cannot map partially overlapping views. Copy the
        # smaller read-only input when a batch is a slice of its own weights.
        a, b = arrays[:2]
        if np.shares_memory(a, b) and (a.ctypes.data, a.nbytes) != (b.ctypes.data, b.nbytes):
            i = 0 if a.nbytes <= b.nbytes else 1
            arrays[i] = arrays[i].copy()
        emulate_co(image, symbol=name, grid=grid, args=(*arrays, *scalars))


def _planned_linear(x, w, plan):
    m, k = x.shape
    n = w.shape[0]
    cfg = plan.cfg
    sk = cfg.split_k
    grid = gemm_v5_grid(m, n, k, cfg)
    out = x.new_empty((m, n), dtype=torch.float32)
    dst = out if sk == 1 else out.new_empty((sk, m, n))
    args = (x.resolve_neg().contiguous(), w.resolve_neg().contiguous(), dst)
    _launch(plan, cfg.target, grid, args, (m, n, k // (sk * cfg.tile_k), k * 2))
    if sk > 1:
        grid = gemm_v5_reduce_grid(m, n, split_k=sk)
        _launch("splitk_reduce", cfg.target, grid, (dst, out), (m, n, sk))
    return out


@torch.library.custom_op("mica::linear", mutates_args=(), device_types=("cpu", "cuda"))
def linear(x: Tensor, w: Tensor, kind: str = "auto") -> Tensor:
    """Return FP32 x @ w.T. Decode reads BF16 inputs directly and accumulates in FP32."""
    kind = select(x, w, kind)
    if isinstance(kind, _Plan):
        return _planned_linear(x, w, kind)
    arch = _arch(x)
    if kind == "v5_fp8" and arch != _FP8_TARGETS[x.dtype]:
        raise ValueError(f"{x.dtype} encoding does not match {arch}")
    grid, tensors, scalars = prepare(x, w, kind)
    out = tensors[-1]
    _launch(kind, arch, grid, tensors, scalars)
    return out[: x.shape[0], : w.shape[0]].contiguous()


@linear.register_fake
def fake_linear(x, w, kind="auto"):
    _check_contract(x, w, kind)
    if kind == "decode_bf16x2":
        torch._check(x.shape[1] % 2 == 0, lambda: "packed BF16 requires even K")
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32)
