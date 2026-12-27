"""Composable kernel primitives: XCD-aware 2D tile swizzling and double-buffered LDS pipelines."""

from __future__ import annotations

from typing import Callable, Sequence

from mica.atoms import (
    CooperativeCopy2D,
    CopyCoords,
    MFMAAtom,
    MFMA_16X16X16_BF16,
    MFMA_16X16X32_BF16,
    MFMA_16X16X32_FP8,
    MFMA_16X16X128_FP4,
    MFMA_32X32X8_BF16,
    MFMA_32X32X16_BF16,
    MfmaCoords,
)
from mica.dsl import Builder, LdsRegion, Val
from mica.tile import AddrExpr, BufferView, LdsPointer, LdsTile


def _s_const(b: Builder, value: int) -> Val | int:
    """Keep small inline constants direct; materialize larger values via `s_mov_b32`."""
    if 0 <= value <= 64:
        return value
    return b.S.u32(value)


def _s_min_const(b: Builder, x: Val, c: int) -> Val:
    c_op = _s_const(b, c)
    out = b.S.u32()
    b.emit("s_cmp_lt_u32", srcs=[x, c_op])
    b.emit("s_cselect_b32", dsts=[out], srcs=[x, c_op])
    return out


def _s_lshr(b: Builder, x: Val, shift: int) -> Val:
    out = b.S.u32()
    b.emit("s_lshr_b32", dsts=[out], srcs=[x, shift])
    return out


def _s_divmod_const(b: Builder, x: Val, d: int) -> tuple[Val, Val]:
    """Exact unsigned 32-bit `(x // d, x % d)` without hardware division."""
    if not (0 < d < (1 << 32)):
        raise ValueError(f"divisor must be in 1..(2^32 - 1), got {d}")
    if d == 1:
        return x, b.S.u32(0)
    if d & (d - 1) == 0:
        shift = d.bit_length() - 1
        q = _s_lshr(b, x, shift)
        r = x & _s_const(b, d - 1)
        return q, r
    shift = (d - 1).bit_length()
    m = ((1 << (32 + shift)) + d - 1) // d
    m_reg = b.S.u32(m & 0xFFFF_FFFF)
    t = b.S.u32()
    b.emit("s_mul_hi_u32", dsts=[t], srcs=[x, m_reg])
    if m < (1 << 32):
        q = _s_lshr(b, t, shift) if shift > 0 else t
    else:
        diff = x - t
        half = _s_lshr(b, diff, 1)
        sumv = half + t
        q = _s_lshr(b, sumv, shift - 1) if shift > 1 else sumv
    r = x - (q * _s_const(b, d))
    return q, r


def xcd_swizzle_coords(
    wx: int,
    wy: int,
    gx: int,
    gy: int,
    *,
    xcds: int = 8,
    group_m: int = 8,
) -> tuple[int, int]:
    """Bijective 2D workgroup remapping combining XCD round-robin and group-M tiling."""
    if min(gx, gy, xcds, group_m) < 1:
        raise ValueError(f"grid/xcds/group_m must be >= 1, got {(gx, gy, xcds, group_m)}")
    if not (0 <= wx < gx and 0 <= wy < gy):
        raise ValueError(f"workgroup {(wx, wy)} out of bounds for grid {(gx, gy)}")
    total = gx * gy
    pid = wy * gx + wx
    if xcds > 1 and total >= xcds:
        xcd = pid % xcds
        local = pid // xcds
        base = total // xcds
        extra = total % xcds
        p = xcd * base + min(xcd, extra) + local
    else:
        p = pid
    eff_gm = min(group_m, gy)
    panel = eff_gm * gx
    gid = p // panel
    rem = p % panel
    first_m = gid * eff_gm
    gm = min(eff_gm, gy - first_m)
    sw_y = first_m + (rem % gm)
    sw_x = rem // gm
    return sw_x, sw_y


def xcd_swizzle_2d(
    b: Builder,
    wgid_x: Val,
    wgid_y: Val,
    *,
    gx: int,
    gy: int,
    xcds: int = 8,
    group_m: int = 8,
) -> tuple[Val, Val]:
    """Emit scalar CDNA instructions computing the exact [`xcd_swizzle_coords`] bijection."""
    if min(gx, gy, xcds, group_m) < 1:
        raise ValueError(f"grid/xcds/group_m must be >= 1, got {(gx, gy, xcds, group_m)}")
    total = gx * gy
    if total >= (1 << 32):
        raise ValueError(f"grid size {total} exceeds 32-bit unsigned range")

    pid = (wgid_y * _s_const(b, gx)) + wgid_x
    if xcds > 1 and total >= xcds:
        local, xcd = _s_divmod_const(b, pid, xcds)
        base = total // xcds
        extra = total % xcds
        p = (xcd * _s_const(b, base)) + local
        if extra:
            p = p + _s_min_const(b, xcd, extra)
    else:
        p = pid

    eff_gm = min(group_m, gy)
    panel = eff_gm * gx
    gid, rem = _s_divmod_const(b, p, panel)
    first_m = gid * _s_const(b, eff_gm)
    tail_gm = gy % eff_gm
    if tail_gm == 0:
        sw_x, dy = _s_divmod_const(b, rem, eff_gm)
        return sw_x, first_m + dy

    # Compute full-panel mapping first, then overwrite in a scalar branch for the tail panel.
    last_first_m = (gy // eff_gm) * eff_gm
    sw_x, dy = _s_divmod_const(b, rem, eff_gm)
    with b.if_scc(first_m.eq(_s_const(b, last_first_m))):
        tx, tdy = _s_divmod_const(b, rem, tail_gm)
        b.emit("s_mov_b32", dsts=[sw_x], srcs=[tx])
        b.emit("s_mov_b32", dsts=[dy], srcs=[tdy])
    return sw_x, first_m + dy


class DoubleBufferPipeline:
    """Explicit multi-stage LDS buffer allocator and unrolled ping-pong scheduler.

    Callers remain responsible for emitting `b.wait_lds(...)` and `b.barrier()` inside
    `prefetch` and `compute` so synchronization stays visible in kernel source.
    """

    def __init__(
        self,
        b: Builder,
        name: str,
        stage_bytes: int,
        *,
        align: int = 16,
        count: int = 2,
    ) -> None:
        if count < 2:
            raise ValueError(f"DoubleBufferPipeline requires count >= 2, got {count}")
        if stage_bytes <= 0:
            raise ValueError(f"stage_bytes must be positive, got {stage_bytes}")
        self._regions = tuple(
            b.alloc_lds(f"{name}_s{i}", stage_bytes, align=align) for i in range(count)
        )

    @property
    def regions(self) -> tuple[LdsRegion, ...]:
        return self._regions

    def stage(self, index: int) -> LdsRegion:
        return self._regions[index % len(self._regions)]

    def unrolled(
        self,
        stages: int,
        *,
        prefetch: Callable[[int, LdsRegion], None],
        compute: Callable[[int, LdsRegion], None],
    ) -> None:
        """Emit prologue prefetch, overlapped steady-state stages, and epilogue compute."""
        if stages <= 0:
            raise ValueError(f"stages must be positive, got {stages}")
        depth = len(self._regions)
        warmup = min(depth - 1, stages)
        for p in range(warmup):
            prefetch(p, self.stage(p))
        for step in range(stages):
            next_p = step + warmup
            if next_p < stages:
                prefetch(next_p, self.stage(next_p))
            compute(step, self.stage(step))


def _wave_reduce_f32(b: Builder, val: Val, combine_op: str) -> Val:
    """Wave64 butterfly reduction over `ds_bpermute_b32`, leaving result in every lane."""
    acc = b.V.f32()
    b.emit("v_mov_b32", dsts=[acc], srcs=[val])
    lane = b.V.u32()
    b.emit("v_and_b32", dsts=[lane], srcs=[63, b.tid_x])
    slot = b.V.u32()
    b.emit("v_lshlrev_b32", dsts=[slot], srcs=[2, lane])
    for distance in (32, 16, 8, 4, 2, 1):
        peer = b.V.u32()
        peer_val = b.V.f32()
        b.emit("v_xor_b32", dsts=[peer], srcs=[distance * 4, slot])
        b.emit("ds_bpermute_b32", dsts=[peer_val], srcs=[peer, acc])
        b.wait(peer_val)
        b.emit(combine_op, dsts=[acc], srcs=[acc, peer_val])
    return acc


def wave_reduce_sum(b: Builder, val: Val) -> Val:
    """Sum `val` across all 64 lanes of a wavefront using `ds_bpermute_b32`."""
    return _wave_reduce_f32(b, val, "v_add_f32")


def wave_reduce_max(b: Builder, val: Val) -> Val:
    """Take the max of `val` across all 64 lanes of a wavefront using `ds_bpermute_b32`."""
    return _wave_reduce_f32(b, val, "v_max_f32")


def _wave_reduce_f32_dpp(b: Builder, val: Val, combine_op: str) -> Val:
    """Wave64 reduction using 4 DPP16 intra-row steps + 2 `ds_bpermute_b32` cross-row steps.

    Assumes all 64 lanes are active (or inactive lanes hold the reduction identity).
    Leaves the reduced result in every lane while cutting LDS traffic 3x vs pure bpermute.
    """
    dpp_op = f"{combine_op}_dpp"
    acc = b.V.f32()
    b.emit("v_mov_b32", dsts=[acc], srcs=[val])
    for dpp_mod in (
        {"KeyVal": {"key": "quad_perm", "value": "[1,0,3,2]"}},
        {"KeyVal": {"key": "quad_perm", "value": "[2,3,0,1]"}},
        {"Flag": "row_half_mirror"},
        {"Flag": "row_mirror"},
    ):
        b.emit(
            dpp_op,
            dsts=[acc],
            srcs=[acc, acc],
            mods=[
                dpp_mod,
                {"KeyVal": {"key": "row_mask", "value": "0xf"}},
                {"KeyVal": {"key": "bank_mask", "value": "0xf"}},
            ],
        )
    lane = b.V.u32()
    b.emit("v_and_b32", dsts=[lane], srcs=[63, b.tid_x])
    slot = b.V.u32()
    b.emit("v_lshlrev_b32", dsts=[slot], srcs=[2, lane])
    for distance in (16, 32):
        peer = b.V.u32()
        peer_val = b.V.f32()
        b.emit("v_xor_b32", dsts=[peer], srcs=[distance * 4, slot])
        b.emit("ds_bpermute_b32", dsts=[peer_val], srcs=[peer, acc])
        b.wait(peer_val)
        b.emit(combine_op, dsts=[acc], srcs=[acc, peer_val])
    return acc


def wave_reduce_sum_dpp(b: Builder, val: Val) -> Val:
    """Sum `val` across all 64 lanes via 4 DPP16 steps + 2 `ds_bpermute_b32` steps."""
    return _wave_reduce_f32_dpp(b, val, "v_add_f32")


def wave_reduce_max_dpp(b: Builder, val: Val) -> Val:
    """Take the max of `val` across all 64 lanes via 4 DPP16 steps + 2 `ds_bpermute_b32` steps."""
    return _wave_reduce_f32_dpp(b, val, "v_max_f32")


def _wg_reduce_f32(
    b: Builder,
    val: Val,
    combine_op: str,
    *,
    use_dpp: bool = False,
    name: str | None = None,
) -> Val:
    """Workgroup-wide FP32 reduction across all waves in `b.wgsize`, broadcast to all lanes."""
    wave_fn = _wave_reduce_f32_dpp if use_dpp else _wave_reduce_f32
    w_val = wave_fn(b, val, combine_op)
    num_waves = (b.wgsize + 63) // 64
    if num_waves <= 1:
        return w_val
    lds_name = name if name is not None else f"wg_red_{len(b._lds_regions)}"
    scratch = b.alloc_lds(lds_name, num_waves * 4, align=4)
    lane = b.V.u32()
    b.emit("v_and_b32", dsts=[lane], srcs=[63, b.tid_x])
    wave_id = b.V.u32()
    b.emit("v_lshrrev_b32", dsts=[wave_id], srcs=[6, b.tid_x])
    wave_off = b.V.u32()
    b.emit("v_lshlrev_b32", dsts=[wave_off], srcs=[2, wave_id])
    with b.lanes(lane.eq(0), skip_if_empty=False):
        b.ds_write(wave_off, w_val, scratch, bytes_width=4)
    b.wait_queue("lgkmcnt", 0)
    b.barrier()
    zero = b.V.u32(0)
    partials = [b.V.f32() for _ in range(num_waves)]
    for wi, p in enumerate(partials):
        b.ds_read(p, zero, scratch, bytes_width=4, offset=wi * 4)
    b.wait(*partials)
    # Trailing barrier keeps `scratch` safe if the caller invokes `wg_reduce_*` inside a loop.
    b.barrier()
    cur = partials
    while len(cur) > 1:
        nxt: list[Val] = []
        for idx in range(0, len(cur), 2):
            if idx + 1 < len(cur):
                merged = b.V.f32()
                b.emit(combine_op, dsts=[merged], srcs=[cur[idx], cur[idx + 1]])
                nxt.append(merged)
            else:
                nxt.append(cur[idx])
        cur = nxt
    return cur[0]


def wg_reduce_sum(b: Builder, val: Val, *, use_dpp: bool = False, name: str | None = None) -> Val:
    """Sum `val` across all lanes of all waves in the workgroup, returning the sum in every lane."""
    return _wg_reduce_f32(b, val, "v_add_f32", use_dpp=use_dpp, name=name)


def wg_reduce_max(b: Builder, val: Val, *, use_dpp: bool = False, name: str | None = None) -> Val:
    """Take the max of `val` across all lanes of all waves in the workgroup."""
    return _wg_reduce_f32(b, val, "v_max_f32", use_dpp=use_dpp, name=name)


def interleave(
    primary: Sequence[Callable[[], None]],
    secondary: Sequence[Callable[[], None]],
) -> None:
    """Evenly interleave `secondary` emitter thunks across `primary` (e.g. loads across MFMAs)."""
    n_p, n_s = len(primary), len(secondary)
    if n_p == 0:
        for fn in secondary:
            fn()
        return
    s_idx = 0
    for p_idx, p_fn in enumerate(primary):
        target = ((p_idx + 1) * n_s + n_p - 1) // n_p
        p_fn()
        while s_idx < target:
            secondary[s_idx]()
            s_idx += 1


__all__ = [
    "AddrExpr",
    "BufferView",
    "CooperativeCopy2D",
    "CopyCoords",
    "DoubleBufferPipeline",
    "LdsPointer",
    "LdsTile",
    "MFMAAtom",
    "MFMA_16X16X16_BF16",
    "MFMA_16X16X32_BF16",
    "MFMA_16X16X32_FP8",
    "MFMA_16X16X128_FP4",
    "MFMA_32X32X8_BF16",
    "MFMA_32X32X16_BF16",
    "MfmaCoords",
    "interleave",
    "wave_reduce_max",
    "wave_reduce_max_dpp",
    "wave_reduce_sum",
    "wave_reduce_sum_dpp",
    "wg_reduce_max",
    "wg_reduce_sum",
    "xcd_swizzle_2d",
    "xcd_swizzle_coords",
]
