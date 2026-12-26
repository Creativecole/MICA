"""End-to-end roundtrip, audit, rewrite-equivalence, and check_async emulation tests for Milestone 2 kernels."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kernels import (
    build_flash_attention,
    build_gemm_fp8_splitk,
    build_gemm_mxfp4_cdna4,
    build_moe_topk_router,
    build_paged_attention,
    build_rmsnorm,
    build_rope,
    build_splitk_reduce,
    build_swiglu,
    flash_attention_grid,
    gemm_fp8_splitk_grid,
    gemm_mxfp4_grid,
    moe_router_grid,
    paged_attention_grid,
    rmsnorm_grid,
    rope_grid,
    splitk_reduce_grid,
    swiglu_grid,
)
from mica import audit_code_object, compile, optimize_binary, roundtrip_co, verify_equivalence
from mica.emu import emulate_co


def _compile_verify_opt(kdef, target: str) -> tuple[bytes, bytes]:
    compiled = compile(kdef, verify_waits=True)
    orig = compiled.emit_co()
    assert roundtrip_co(orig, target=target).rebuilt == orig
    errors = [
        f
        for r in audit_code_object(orig, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert not errors, errors
    opt = optimize_binary(orig)
    assert verify_equivalence(orig, opt.rebuilt)["verified"] is True
    return orig, opt.rebuilt


def _run_both(orig: bytes, opt: bytes, symbol: str, grid, make_args) -> tuple[list[np.ndarray], list[np.ndarray]]:
    args_a = make_args()
    args_b = make_args()
    emulate_co(orig, symbol=symbol, grid=grid, args=args_a, check_async=True)
    emulate_co(opt, symbol=symbol, grid=grid, args=args_b, check_async=True)
    arrs_a = [a for a in args_a if isinstance(a, np.ndarray)]
    arrs_b = [b for b in args_b if isinstance(b, np.ndarray)]
    for aa, bb in zip(arrs_a, arrs_b, strict=True):
        assert np.array_equal(aa.view(np.uint8), bb.view(np.uint8)), f"opt mismatch on {symbol}"
    return arrs_a, arrs_b


def _decode_e4m3_fnuz(val: int) -> float:
    if val == 0x80:
        return float("nan")
    sign = -1.0 if (val & 0x80) else 1.0
    exp = (val >> 3) & 0xF
    mant = val & 0x7
    if exp == 0:
        return sign * mant * (2.0 ** -10)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 8))


def _decode_e4m3_ocp(val: int) -> float:
    if (val & 0x7F) == 0x7F:
        return float("nan")
    sign = -1.0 if (val & 0x80) else 1.0
    exp = (val >> 3) & 0xF
    mant = val & 0x7
    if exp == 0:
        return sign * mant * (2.0 ** -9)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def _decode_e2m1(nibble: int) -> float:
    sign = -1.0 if (nibble & 0x8) else 1.0
    exp = (nibble >> 1) & 0x3
    mant = nibble & 0x1
    if exp == 0:
        return sign * mant * 0.5
    return sign * (1.0 + mant * 0.5) * (2.0 ** (exp - 1))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("wgsize,hidden", [(64, 64), (256, 300)])
def test_rmsnorm(target: str, wgsize: int, hidden: int) -> None:
    rng = np.random.default_rng(1)
    rows = 3
    eps = 1e-5
    x = rng.normal(0, 1, (rows, hidden)).astype(np.float32)
    w = rng.normal(1, 0.2, (hidden,)).astype(np.float32)
    kdef = build_rmsnorm(target=target, wgsize=wgsize)
    orig, opt = _compile_verify_opt(kdef, target)
    grid = rmsnorm_grid(rows, hidden, wgsize=wgsize)

    def make_args():
        return (x.copy(), w.copy(), np.full((rows, hidden), -9.0, dtype=np.float32), rows, hidden, eps)

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    ref = (x / rms) * w
    np.testing.assert_allclose(outs[2], ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_rope(target: str, head_dim: int) -> None:
    rng = np.random.default_rng(2)
    tokens, num_heads = 3, 4
    half = head_dim // 2
    x = rng.normal(0, 1, (tokens, num_heads, head_dim)).astype(np.float32)
    angles = rng.uniform(-3.0, 3.0, (tokens, half)).astype(np.float32)
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    kdef = build_rope(target=target, wgsize=64)
    orig, opt = _compile_verify_opt(kdef, target)
    grid = rope_grid(tokens, num_heads, head_dim)

    def make_args():
        return (
            x.copy(),
            cos.copy(),
            sin.copy(),
            np.zeros_like(x),
            num_heads,
            head_dim,
        )

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    x0, x1 = x[..., :half], x[..., half:]
    c = cos[:, None, :]
    s = sin[:, None, :]
    ref = np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)
    np.testing.assert_allclose(outs[3], ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_swiglu(target: str) -> None:
    rng = np.random.default_rng(3)
    n = 300
    gate = rng.uniform(-6.0, 6.0, n).astype(np.float32)
    gate[0] = 0.0
    up = rng.normal(0, 2.0, n).astype(np.float32)
    kdef = build_swiglu(target=target, wgsize=256)
    orig, opt = _compile_verify_opt(kdef, target)
    grid = swiglu_grid(n, wgsize=256)

    def make_args():
        return (gate.copy(), up.copy(), np.zeros(n, dtype=np.float32), n)

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    ref = (gate / (1.0 + np.exp(-gate))) * up
    np.testing.assert_allclose(outs[2], ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("causal,head_dim", [(False, 64), (True, 64), (True, 128)])
def test_flash_attention(target: str, causal: bool, head_dim: int) -> None:
    rng = np.random.default_rng(4)
    bh, sq, skv = 2, 5, 7
    scale = float(head_dim ** -0.5)
    q = rng.normal(0, 0.7, (bh, sq, head_dim)).astype(np.float32)
    k = rng.normal(0, 0.7, (bh, skv, head_dim)).astype(np.float32)
    v = rng.normal(0, 0.7, (bh, skv, head_dim)).astype(np.float32)
    kdef = build_flash_attention(target=target, head_dim=head_dim, causal=causal)
    orig, opt = _compile_verify_opt(kdef, target)
    grid = flash_attention_grid(bh, sq, skv, head_dim)

    def make_args():
        return (q.copy(), k.copy(), v.copy(), np.zeros_like(q), sq, skv, scale)

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    scores = np.einsum("hqd,hkd->hqk", q, k) * scale
    if causal:
        mask = np.arange(skv)[None, :] > np.arange(sq)[:, None]
        scores = np.where(mask[None, :, :], -1e30, scores)
    m = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - m)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ref = np.einsum("hqk,hkd->hqd", probs, v)
    np.testing.assert_allclose(outs[3], ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_paged_attention_gqa(target: str) -> None:
    rng = np.random.default_rng(5)
    num_seqs, num_heads, num_kv_heads, block_size, head_dim = 2, 4, 2, 4, 64
    num_blocks, max_blocks = 8, 3
    scale = float(head_dim ** -0.5)
    q = rng.normal(0, 0.7, (num_seqs, num_heads, head_dim)).astype(np.float32)
    k_cache = rng.normal(0, 0.7, (num_blocks, num_kv_heads, block_size, head_dim)).astype(np.float32)
    v_cache = rng.normal(0, 0.7, (num_blocks, num_kv_heads, block_size, head_dim)).astype(np.float32)
    block_tables = np.array([[5, 1, 7], [2, 0, 6]], dtype=np.uint32)
    context_lens = np.array([9, 5], dtype=np.uint32)
    kdef = build_paged_attention(
        target=target,
        head_dim=head_dim,
        block_size=block_size,
        gqa_ratio=num_heads // num_kv_heads,
    )
    orig, opt = _compile_verify_opt(kdef, target)
    grid = paged_attention_grid(
        num_seqs, num_heads, head_dim,
        num_kv_heads=num_kv_heads, num_blocks=num_blocks, max_blocks=max_blocks,
        block_size=block_size, gqa_ratio=num_heads // num_kv_heads,
    )

    def make_args():
        return (
            q.copy(),
            k_cache.copy(),
            v_cache.copy(),
            block_tables.copy(),
            context_lens.copy(),
            np.zeros_like(q),
            num_heads,
            num_kv_heads,
            max_blocks,
            scale,
        )

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    ref = np.zeros_like(q)
    for s in range(num_seqs):
        clen = int(context_lens[s])
        for h in range(num_heads):
            kvh = h // (num_heads // num_kv_heads)
            ks = np.stack(
                [k_cache[block_tables[s, p // block_size], kvh, p % block_size] for p in range(clen)]
            )
            vs = np.stack(
                [v_cache[block_tables[s, p // block_size], kvh, p % block_size] for p in range(clen)]
            )
            sc = (ks @ q[s, h]) * scale
            p = np.exp(sc - np.max(sc))
            p /= np.sum(p)
            ref[s, h] = p @ vs
    np.testing.assert_allclose(outs[5], ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_gemm_fp8_splitk_and_reduce(target: str) -> None:
    rng = np.random.default_rng(6)
    m, n, k, split_k = 64, 64, 128, 2
    # Use clean FP8 byte values (small signed normals, avoiding NaN encodings).
    pool = np.array([0x00, 0x38, 0x3C, 0x40, 0xB8, 0xBC, 0xC0, 0x30], dtype=np.uint8)
    a = pool[rng.integers(0, len(pool), (m, k))]
    b = pool[rng.integers(0, len(pool), (n, k))]
    dec = _decode_e4m3_fnuz if target == "gfx942" else _decode_e4m3_ocp
    lut = np.array([dec(i) for i in range(256)], dtype=np.float32)
    ref = lut[a] @ lut[b].T

    k_gemm = build_gemm_fp8_splitk(target=target)
    orig_g, opt_g = _compile_verify_opt(k_gemm, target)
    grid_g = gemm_fp8_splitk_grid(m, n, k, split_k=split_k)
    k_steps_per_split = k // (32 * split_k)

    def make_g_args():
        return (
            a.copy(),
            b.copy(),
            np.zeros((split_k, m, n), dtype=np.float32),
            m,
            n,
            k_steps_per_split,
            k,
        )

    outs_g, _ = _run_both(orig_g, opt_g, k_gemm.name, grid_g, make_g_args)
    partials = outs_g[2]

    k_red = build_splitk_reduce(target=target)
    orig_r, opt_r = _compile_verify_opt(k_red, target)
    total = m * n
    grid_r = splitk_reduce_grid(total, split_k=split_k)

    def make_r_args():
        return (partials.copy(), np.zeros((m, n), dtype=np.float32), total, split_k)

    outs_r, _ = _run_both(orig_r, opt_r, k_red.name, grid_r, make_r_args)
    np.testing.assert_allclose(outs_r[1], ref, rtol=0, atol=0)


def test_gemm_mxfp4_cdna4() -> None:
    with pytest.raises(ValueError, match="gfx950"):
        build_gemm_mxfp4_cdna4(target="gfx942")

    rng = np.random.default_rng(7)
    m, n, k = 16, 16, 128
    a_packed = rng.integers(0, 256, (m, k // 2), dtype=np.uint8)
    b_packed = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
    sa = rng.integers(125, 130, (m, k // 32), dtype=np.uint8)
    sb = rng.integers(125, 130, (n, k // 32), dtype=np.uint8)

    kdef = build_gemm_mxfp4_cdna4(target="gfx950")
    orig, opt = _compile_verify_opt(kdef, "gfx950")
    grid = gemm_mxfp4_grid(m, n, k)

    def make_args():
        return (
            a_packed.copy(),
            b_packed.copy(),
            sa.copy(),
            sb.copy(),
            np.zeros((m, n), dtype=np.float32),
            m,
            n,
            k // 128,
        )

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    lut4 = np.array([_decode_e2m1(i) for i in range(16)], dtype=np.float32)

    def unpack_scaled(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
        lo = lut4[packed & 0xF]
        hi = lut4[(packed >> 4) & 0xF]
        vals = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
        vals[:, 0::2] = lo
        vals[:, 1::2] = hi
        s_exp = np.repeat((2.0 ** (scales.astype(np.float32) - 127.0)), 32, axis=1)
        return vals * s_exp

    ref = unpack_scaled(a_packed, sa) @ unpack_scaled(b_packed, sb).T
    np.testing.assert_allclose(outs[4], ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("top_k,renorm", [(2, True), (4, False)])
def test_moe_topk_router_and_ties(target: str, top_k: int, renorm: bool) -> None:
    rng = np.random.default_rng(8)
    tokens, num_experts = 3, 12
    logits = rng.normal(0, 1.5, (tokens, num_experts)).astype(np.float32)
    # Force an exact tie on token 1 between experts 2 and 7.
    logits[1, :] = -2.0
    logits[1, 2] = 3.0
    logits[1, 7] = 3.0

    kdef = build_moe_topk_router(target=target, top_k=top_k, renormalize=renorm)
    orig, opt = _compile_verify_opt(kdef, target)
    grid = moe_router_grid(tokens, num_experts)

    def make_args():
        return (
            logits.copy(),
            np.zeros((tokens, top_k), dtype=np.float32),
            np.zeros((tokens, top_k), dtype=np.uint32),
            tokens,
            num_experts,
        )

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    got_w, got_id = outs[1], outs[2]

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    for t in range(tokens):
        order = np.argsort(-probs[t], kind="stable")[:top_k]
        ref_w = probs[t, order]
        if renorm:
            ref_w = ref_w / np.sum(ref_w)
        np.testing.assert_array_equal(got_id[t], order.astype(np.uint32))
        np.testing.assert_allclose(got_w[t], ref_w, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("wgsize", range(64, 1025, 64))
def test_last_fp32_workgroup_fits_byte_offsets(wgsize):
    limit = min((1 << 30) - 1, ((1 << 30) // wgsize) * wgsize)
    for grid in (swiglu_grid, lambda n, **kw: rmsnorm_grid(1, n, **kw)):
        assert grid(limit, wgsize=wgsize)
        with pytest.raises(ValueError):
            grid(limit + 1, wgsize=wgsize)


@pytest.mark.parametrize("heads,dim", [(1, 64), (1, 128), (65535, 64)])
def test_flash_kv_row_and_byte_limits(heads, dim):
    limit = ((1 << 32) - 1) // max(heads, 4 * dim)
    assert flash_attention_grid(heads, 1, limit, dim) == (1, heads, 1)
    with pytest.raises(ValueError):
        flash_attention_grid(heads, 1, limit + 1, dim)


def test_paged_table_and_kv_limits():
    options = dict(num_kv_heads=2, gqa_ratio=2, num_blocks=(1 << 27) - 1, max_blocks=16384)
    assert paged_attention_grid(65535, 4, 64, **options) == (4, 65535, 1)
    for changes in (
        {"max_blocks": 16385}, {"num_blocks": 1 << 27}, {"num_kv_heads": 3},
        {"max_blocks": 0}, {"num_blocks": 0}, {"block_size": 3}, {"gqa_ratio": 4},
        {"block_size": 1 << 20, "num_blocks": 1},
    ):
        with pytest.raises(ValueError):
            paged_attention_grid(65535, 4, 64, **(options | changes))


def test_descriptor_limits_cover_partial_planes_and_mxfp4():
    from kernels import gemm_v5_reduce_grid

    for grid in (lambda n, s: splitk_reduce_grid(n, split_k=s),
                 lambda n, s: gemm_v5_reduce_grid(1, n, split_k=s)):
        assert grid((1 << 29) - 2, 2)[0] == 1 << 21
        for n, parts in [(1 << 29, 2), (2, 0), (2, -1)]:
            with pytest.raises(ValueError):
                grid(n, parts)
    assert gemm_mxfp4_grid(16, 16, (1 << 29) - 128) == (1, 1, 1)
    for dims in ((16, 16, 1 << 29), (32768, 32768, 128)):
        with pytest.raises(ValueError, match="32-bit"):
            gemm_mxfp4_grid(*dims)


def test_moe_router_extreme_negative_nan_and_topk_bounds():
    with pytest.raises(ValueError, match="top_k"):
        moe_router_grid(1, 2, top_k=4)
    kdef = build_moe_topk_router(target="gfx942", top_k=2, renormalize=True)
    co = compile(kdef, verify_waits=True).emit_co()
    for logits in (
        np.array([[-2.0e30, -2.0e30, -2.0e30, -2.0e30]], dtype=np.float32),
        np.array([[np.nan, np.nan, np.nan, np.nan]], dtype=np.float32),
    ):
        got_w = np.zeros((1, 2), dtype=np.float32)
        got_id = np.zeros((1, 2), dtype=np.uint32)
        emulate_co(co, symbol=kdef.name, grid=(1, 1, 1), args=(logits.copy(), got_w, got_id, 1, 4))
        assert np.all(got_id < 4), f"out-of-range expert ids: {got_id}"
        assert np.all(np.isfinite(got_w)) and np.all(got_w >= 0.0), got_w


def test_attention_zero_context_returns_zero_without_nan():
    fa = compile(build_flash_attention(target="gfx942", head_dim=64), verify_waits=True)
    q = np.ones((1, 64), dtype=np.float32)
    kv = np.ones((1, 64), dtype=np.float32)
    out = np.full((1, 64), 9.0, dtype=np.float32)
    fa.emulate(grid=(1, 1, 1), args=(q, kv, kv, out, 1, 0, np.float32(0.125)))
    np.testing.assert_array_equal(out, np.zeros_like(out))

    pa = compile(build_paged_attention(target="gfx942", head_dim=64, block_size=16), verify_waits=True)
    bt = np.zeros((1, 1), dtype=np.int32)
    ctx = np.zeros((1,), dtype=np.int32)
    k_cache = np.ones((1, 1, 16, 64), dtype=np.float32)
    v_cache = np.ones((1, 1, 16, 64), dtype=np.float32)
    pa_out = np.full((1, 1, 64), 9.0, dtype=np.float32)
    pa.emulate(grid=(1, 1, 1), args=(q, k_cache, v_cache, bt, ctx, pa_out, 1, 1, 1, np.float32(0.125)))
    np.testing.assert_array_equal(pa_out, np.zeros_like(pa_out))


@pytest.mark.parametrize(
    "target,head_dim,causal,gqa_ratio,double_buffer,bh,sq,skv",
    [
        ("gfx942", 64, False, 1, True, 2, 71, 53),
        ("gfx942", 64, True, 2, True, 2, 71, 53),
        ("gfx942", 64, True, 1, True, 1, 16, 16),
        ("gfx942", 128, True, 1, True, 1, 19, 37),
        ("gfx950", 64, False, 1, True, 2, 71, 53),
        ("gfx950", 64, True, 2, True, 2, 64, 48),
        ("gfx950", 128, True, 1, True, 1, 19, 37),
        ("gfx950", 128, True, 1, False, 1, 35, 35),
    ],
)
def test_flash_attention_mfma_bf16(
    target: str,
    head_dim: int,
    causal: bool,
    gqa_ratio: int,
    double_buffer: bool,
    bh: int,
    sq: int,
    skv: int,
) -> None:
    from kernels.flash_attention import (
        FlashAttnMfmaConfig,
        build_flash_attention_mfma,
        flash_attention_mfma_grid,
    )
    from mica import analyze_binary
    from mica.emu import bf16_bits

    cfg = FlashAttnMfmaConfig(
        head_dim=head_dim,
        causal=causal,
        gqa_ratio=gqa_ratio,
        double_buffer=double_buffer,
        target=target,
    )
    kdef = build_flash_attention_mfma(cfg)
    orig, opt = _compile_verify_opt(kdef, target)

    lds = analyze_binary(orig)["metrics"]["lds_conflicts"]
    assert lds["total_ds_ops"] > 0
    assert lds["unanalyzed_ds_ops"] == 0
    assert lds["conflicted_ops"] == 0
    assert lds["max_way_conflict"] == 1

    rng = np.random.default_rng(17 + head_dim + sq)
    q_raw = rng.normal(0.0, 0.5, (bh, sq, head_dim)).astype(np.float32)
    k_raw = rng.normal(0.0, 0.5, (bh // gqa_ratio, skv, head_dim)).astype(np.float32)
    v_raw = rng.normal(0.0, 0.5, (bh // gqa_ratio, skv, head_dim)).astype(np.float32)
    q_bits, k_bits, v_bits = bf16_bits(q_raw), bf16_bits(k_raw), bf16_bits(v_raw)
    q_f = (q_bits.astype(np.uint32) << 16).view(np.float32)
    k_f = (k_bits.astype(np.uint32) << 16).view(np.float32)
    v_f = (v_bits.astype(np.uint32) << 16).view(np.float32)
    scale = float(1.0 / math.sqrt(head_dim))
    grid = flash_attention_mfma_grid(bh, sq, skv, cfg)

    def make_args():
        return (
            q_bits.copy(),
            k_bits.copy(),
            v_bits.copy(),
            np.zeros((bh, sq, head_dim), dtype=np.float32),
            sq,
            skv,
            np.float32(scale),
        )

    outs, _ = _run_both(orig, opt, kdef.name, grid, make_args)
    ref = np.zeros((bh, sq, head_dim), dtype=np.float32)
    for h in range(bh):
        kh = h // gqa_ratio
        sc = (q_f[h] @ k_f[kh].T) * scale
        if causal:
            sc = np.where(np.triu(np.ones((sq, skv), dtype=bool), k=1), -np.inf, sc)
        mx = np.max(sc, axis=-1, keepdims=True)
        ex = np.where(np.isfinite(mx), np.exp(sc - mx), 0.0)
        denom = np.sum(ex, axis=-1, keepdims=True)
        p = np.where(denom > 0, ex / denom, 0.0)
        ref[h] = p @ v_f[kh]
    np.testing.assert_allclose(outs[3], ref, rtol=3e-3, atol=3e-3)
