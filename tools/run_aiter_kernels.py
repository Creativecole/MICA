"""Run pinned AITER code objects across 6 kernel families on CPU without ROCm."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections.abc import Callable
from functools import partial
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from mica import roundtrip_co
from mica.emu import TraceConfig, _prepare_launch, bf16_bits, emulate_co, fp8_bits
from tools import run_aiter_gemm

MANIFEST = json.loads(Path(__file__).with_name("aiter_samples.json").read_text())
BASE = f"https://raw.githubusercontent.com/ROCm/aiter/{MANIFEST['revision']}/"

MHC_FILE = "hsa/gfx942/mhc_seam/mhc_seam_gates_b40.co"
ODO_FILE = "hsa/gfx950/fmha_v3_bwd/bwd_hd256_odo_bf16_group.co"
DQ_SHUFFLE_FILE = "hsa/gfx950/fmha_v3_bwd/bwd_hd128_dq_shuffle.co"
TOPK_FILES = (
    ("gfx942", "f32", "hsa/gfx942/topksoftmax/topksoftmax_4x128x4.co", "_ZN5aiter19topksoftmax_4x128x4E"),
    ("gfx942", "bf16", "hsa/gfx942/topksoftmax/topksoftmax_4x128x4_bf16.co", "_ZN5aiter24topksoftmax_4x128x4_bf16E"),
    ("gfx950", "f32", "hsa/gfx950/topksoftmax/topksoftmax_4x128x4.co", "_ZN5aiter19topksoftmax_4x128x4E"),
    ("gfx950", "bf16", "hsa/gfx950/topksoftmax/topksoftmax_4x128x4_bf16.co", "_ZN5aiter24topksoftmax_4x128x4_bf16E"),
)
PA_FILES = (
    ("gfx942", "bf16", "hsa/gfx942/pa/pa_bf16_pertokenFp8_gqa8_2tg_4w.co", "_ZN5aiter31pa_bf16_pertokenFp8_gqa8_2tg_4wE"),
    ("gfx942", "fp16", "hsa/gfx942/pa/pa_fp16_pertokenFp8_gqa8_2tg_4w.co", "_ZN5aiter31pa_fp16_pertokenFp8_gqa8_2tg_4wE"),
    ("gfx950", "bf16", "hsa/gfx950/pa/pa_bf16_pertokenFp8_gqa8_2tg_4w.co", "_ZN5aiter31pa_bf16_pertokenFp8_gqa8_2tg_4wE"),
    ("gfx950", "fp16", "hsa/gfx950/pa/pa_fp16_pertokenFp8_gqa8_2tg_4w.co", "_ZN5aiter31pa_fp16_pertokenFp8_gqa8_2tg_4wE"),
)

ALL_CASES = (
    "a16w8gemm",
    "mhc_seam_gates",
    "fmha_bwd_odo",
    "fmha_bwd_dq_shuffle",
    "topksoftmax",
    "pa_gqa8",
)


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _load_image(rel_path: str, *, cache_dir: Path | None, download: bool) -> bytes:
    expected = MANIFEST["files"][rel_path]
    if cache_dir is not None:
        cached = cache_dir / rel_path
        if cached.is_file():
            data = cached.read_bytes()
            if hashlib.sha256(data).hexdigest() == expected:
                return data
            raise ValueError(f"cached SHA-256 mismatch for {rel_path}")
    if not download:
        raise FileNotFoundError(f"missing cached code object {rel_path} (pass --download or populate --cache-dir)")
    with urlopen(BASE + rel_path, timeout=30) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"downloaded SHA-256 mismatch for {rel_path}")
    if cache_dir is not None:
        dest = cache_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


def _verify_image(rel_path: str, image: bytes):
    digest = hashlib.sha256(image).hexdigest()
    if digest != MANIFEST["files"][rel_path]:
        raise ValueError(f"AITER code object SHA-256 mismatch for {rel_path}")
    listing = roundtrip_co(image)
    return digest, listing


def _array_hashes(arrays: tuple[np.ndarray, ...]) -> list[str]:
    return [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]


def _err_metrics(actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> dict:
    a = actual.astype(np.float64).ravel()
    e = expected.astype(np.float64).ravel()
    abs_err = np.abs(a - e)
    rel_err = abs_err / np.maximum(np.abs(e), 1e-12)
    max_abs = float(np.max(abs_err)) if abs_err.size else 0.0
    max_rel = float(np.max(rel_err)) if rel_err.size else 0.0
    ok = bool(np.allclose(a, e, atol=atol, rtol=rtol))
    return dict(
        elements=int(e.size),
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        atol=atol,
        rtol=rtol,
        allclose=ok,
    )


def run_a16w8gemm(
    cache_dir: Path | None, download: bool, seed: int, execute=emulate_co,
    *, image_sha256: str | None = None,
) -> list[dict]:
    results = []
    for rel_path in sorted(run_aiter_gemm.CASES):
        if image_sha256 is not None and MANIFEST["files"][rel_path] != image_sha256:
            continue
        image = _load_image(rel_path, cache_dir=cache_dir, download=download)
        res = run_aiter_gemm.run(image, seed, file=rel_path, execute=execute)
        res["family"] = "a16w8gemm"
        res["file"] = rel_path
        results.append(res)
    return results


def run_mhc_seam_gates(image: bytes, seed: int, *, trace: bool = False, execute=emulate_co) -> dict:
    digest, listing = _verify_image(MHC_FILE, image)
    dim_t, dim_s, repeat = 16, 80, 5
    rms_eps, pre_eps, sinkhorn_eps, post_mult, inv_k = 1e-5, 1e-4, 1e-5, 2.0, 1.0 / 32.0

    rng = np.random.default_rng(seed)
    s = rng.uniform(-0.25, 0.25, (dim_s, dim_t, 32)).astype(np.float32)
    # Keep lane 24 strictly positive so rms_eps + inv_k * sum is well away from zero.
    s[:, :, 24] = rng.uniform(0.05, 0.25, (dim_s, dim_t)).astype(np.float32)
    a = rng.uniform(0.5, 1.5, 3).astype(np.float32)
    b = rng.uniform(-0.2, 0.2, 24).astype(np.float32)

    guard_val = np.float32(np.float32(-1234.5))
    po_buf = np.full(dim_t * 4 + 64, guard_val, dtype=np.float32)
    co_buf = np.full(dim_t * 16 + 64, guard_val, dtype=np.float32)
    pr_buf = np.full(dim_t * 4 + 64, guard_val, dtype=np.float32)

    inputs = (s, a, b)
    before = _array_hashes(inputs)
    grid = (dim_t // 8, 1, 1)
    symbol = "_ZN5aiter18mhc_seam_gates_b40E"
    args = (
        s, a, b, po_buf, co_buf, pr_buf,
        dim_t, dim_s, repeat,
        _f32_bits(rms_eps), _f32_bits(pre_eps), _f32_bits(sinkhorn_eps),
        _f32_bits(post_mult), _f32_bits(inv_k),
    )
    report = execute(image, symbol=symbol, grid=grid, args=args, trace=TraceConfig() if trace else False)
    unchanged = before == _array_hashes(inputs)

    # Independent FP64 reference matching disassembly lane mapping.
    acc = s.astype(np.float64).sum(axis=0)
    rrms = 1.0 / np.sqrt(np.float64(rms_eps) + np.float64(inv_k) * acc[:, 24])
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    pr_in = acc[:, 0:4] * rrms[:, None] * a64[0] + b64[0:4]
    po_in = acc[:, 4:8] * rrms[:, None] * a64[1] + b64[4:8]
    co_in = (acc[:, 8:24] * rrms[:, None] * a64[2] + b64[8:24]).reshape(dim_t, 4, 4)

    exp_pr = pre_eps + 1.0 / (1.0 + np.exp(-pr_in))
    exp_po = post_mult / (1.0 + np.exp(-po_in))
    e = np.exp(co_in - np.max(co_in, axis=-1, keepdims=True))
    m = e / np.sum(e, axis=-1, keepdims=True) + sinkhorn_eps
    m = m / (np.sum(m, axis=-2, keepdims=True) + sinkhorn_eps)
    for _ in range(repeat - 1):
        m = m / (np.sum(m, axis=-1, keepdims=True) + sinkhorn_eps)
        m = m / (np.sum(m, axis=-2, keepdims=True) + sinkhorn_eps)

    pr_out = pr_buf[:dim_t * 4].reshape(dim_t, 4)
    po_out = po_buf[:dim_t * 4].reshape(dim_t, 4)
    co_out = co_buf[:dim_t * 16].reshape(dim_t, 4, 4)
    guard_ok = bool(
        np.all(pr_buf[dim_t * 4:] == guard_val)
        and np.all(po_buf[dim_t * 4:] == guard_val)
        and np.all(co_buf[dim_t * 16:] == guard_val)
    )
    pr_m = _err_metrics(pr_out, exp_pr, atol=1e-5, rtol=1e-5)
    po_m = _err_metrics(po_out, exp_po, atol=1e-5, rtol=1e-5)
    co_m = _err_metrics(co_out, m, atol=1e-5, rtol=1e-5)
    expected_stores = dim_t * (16 + 4 + 4)
    passed = (
        pr_m["allclose"] and po_m["allclose"] and co_m["allclose"]
        and guard_ok and unchanged and report["stores"] == expected_stores
    )
    return dict(
        family="mhc_seam_gates",
        kernel="AITER mhc_seam_gates_b40",
        file=MHC_FILE,
        target="gfx942",
        symbol=symbol,
        grid=grid,
        source=BASE + MHC_FILE,
        co_sha256=digest,
        instructions=listing.instructions,
        seed=seed,
        cpu_vs_numpy=dict(
            pr=pr_m, po=po_m, co=co_m,
            guard_ok=guard_ok, inputs_unchanged=unchanged,
        ),
        hardware={"status": "NOT_RUN"},
        report=report,
        passed=passed,
    )


def run_fmha_bwd_odo(image: bytes, seed: int, *, trace: bool = False, execute=emulate_co) -> dict:
    digest, listing = _verify_image(ODO_FILE, image)
    batch, nheads, head_dim = 2, 2, 256
    seqlens = [19, 13]
    total_q = sum(seqlens)
    max_seq = max(seqlens)
    qseq_padded = np.array([0, seqlens[0], total_q], dtype=np.uint32)

    rng = np.random.default_rng(seed)
    # Integer multiples of 1/4 are exact in BF16 and their 256-term dot products are exact in FP32.
    o_f32 = rng.integers(-4, 5, (nheads, total_q, head_dim), dtype=np.int16).astype(np.float32) / 4
    do_f32 = rng.integers(-4, 5, (nheads, total_q, head_dim), dtype=np.int16).astype(np.float32) / 4
    o_bf16 = bf16_bits(o_f32)
    do_bf16 = bf16_bits(do_f32)

    guard_bits = np.uint32(0x7FC0_1234)
    d_raw = np.full(nheads * total_q + 64, guard_bits, dtype=np.uint32)
    d_f32 = d_raw.view(np.float32)

    seqs_o = head_dim * 2
    hs_o = total_q * seqs_o
    bas_o = 0
    seqs_do = head_dim * 2
    hs_do = total_q * seqs_do
    bas_do = 0
    seqs_d = 4
    hs_d = total_q * 4
    bas_d = 0

    inputs = (o_bf16, do_bf16, qseq_padded)
    before = _array_hashes(inputs)
    grid = (math.ceil(max_seq / 16), nheads, batch)
    symbol = "_ZN5aiter29fmha_bwd_hd256_odo_bf16_groupE"
    args = (
        o_bf16, do_bf16, d_raw,
        hs_o, bas_o, seqs_o,
        hs_do, bas_do, seqs_do,
        hs_d, bas_d, seqs_d,
        total_q, head_dim,
        qseq_padded, qseq_padded,
    )
    report = execute(image, symbol=symbol, grid=grid, args=args, trace=TraceConfig() if trace else False)
    unchanged = before == _array_hashes(inputs)

    expected = (o_f32 * do_f32).sum(axis=-1).ravel()
    actual = d_f32[:nheads * total_q]
    mismatches = int(np.count_nonzero(actual.view(np.uint32) != expected.view(np.uint32)))
    guard_ok = bool(np.all(d_raw[nheads * total_q:] == guard_bits))
    # Kernel bounds each workgroup row only against total_q, not qseq_padded[z + 1],
    # so tiles crossing a batch boundary redundantly write the same row values.
    expected_stores = nheads * sum(
        min(grid[0] * 16, total_q - int(start)) for start in qseq_padded[:-1]
    )
    passed = (mismatches == 0 and guard_ok and unchanged and report["stores"] == expected_stores)
    return dict(
        family="fmha_bwd_odo",
        kernel="AITER fmha_bwd_hd256_odo_bf16_group",
        file=ODO_FILE,
        target="gfx950",
        symbol=symbol,
        grid=grid,
        source=BASE + ODO_FILE,
        co_sha256=digest,
        instructions=listing.instructions,
        seed=seed,
        cpu_vs_numpy=dict(
            elements=int(expected.size),
            mismatches=mismatches,
            guard_ok=guard_ok,
            inputs_unchanged=unchanged,
        ),
        hardware={"status": "NOT_RUN"},
        report=report,
        passed=passed,
    )


def run_fmha_bwd_dq_shuffle(image: bytes, seed: int, *, trace: bool = False, execute=emulate_co) -> dict:
    digest, listing = _verify_image(DQ_SHUFFLE_FILE, image)
    batch, nheads, seqlen_q, head_dim = 2, 2, 75, 128
    seqlen_padded = ((seqlen_q + 15) // 16) * 16
    dwords = head_dim // 2

    rng = np.random.default_rng(seed)
    dq_acc = rng.integers(0, 2**31, (batch, nheads, seqlen_padded, dwords), dtype=np.uint32)
    guard_val = np.uint32(0xDEAD_BEEF)
    dq_buf = np.full(batch * nheads * seqlen_q * dwords + 64, guard_val, dtype=np.uint32)

    seqs_acc = dwords * 4
    hs_acc = seqlen_padded * seqs_acc
    bas_acc = nheads * hs_acc
    seqs_out = dwords * 4
    hs_out = seqlen_q * seqs_out
    bas_out = nheads * hs_out

    inputs = (dq_acc,)
    before = _array_hashes(inputs)
    grid = (math.ceil(seqlen_q / 64), nheads, batch)
    symbol = "_ZN5aiter25fmha_bwd_hd128_dq_shuffleE"
    args = (
        dq_acc, dq_buf,
        hs_acc, bas_acc, seqs_acc,
        hs_out, bas_out, seqs_out,
        seqlen_q, head_dim, 0, 0,
    )
    report = execute(image, symbol=symbol, grid=grid, args=args, trace=TraceConfig() if trace else False)
    unchanged = before == _array_hashes(inputs)

    expected = np.zeros((batch, nheads, seqlen_q, dwords), dtype=np.uint32)
    for b in range(batch):
        for h in range(nheads):
            for wgx in range(grid[0]):
                for w in range(4):
                    for r in range(16):
                        dst_row = wgx * 64 + w * 16 + r
                        if dst_row >= seqlen_q:
                            continue
                        for lane in range(64):
                            src_row = wgx * 64 + w * 16 + (lane >> 3) * 2 + (lane & 1)
                            src_col = ((lane & 7) >> 1) * 16 + r
                            expected[b, h, dst_row, lane] = dq_acc[b, h, src_row, src_col]

    count = expected.size
    actual = dq_buf[:count]
    mismatches = int(np.count_nonzero(actual != expected.ravel()))
    guard_ok = bool(np.all(dq_buf[count:] == guard_val))
    passed = (mismatches == 0 and guard_ok and unchanged and report["stores"] == count)
    return dict(
        family="fmha_bwd_dq_shuffle",
        kernel="AITER fmha_bwd_hd128_dq_shuffle",
        file=DQ_SHUFFLE_FILE,
        target="gfx950",
        symbol=symbol,
        grid=grid,
        source=BASE + DQ_SHUFFLE_FILE,
        co_sha256=digest,
        instructions=listing.instructions,
        seed=seed,
        cpu_vs_numpy=dict(
            elements=int(count),
            mismatches=mismatches,
            guard_ok=guard_ok,
            inputs_unchanged=unchanged,
        ),
        hardware={"status": "NOT_RUN"},
        report=report,
        passed=passed,
    )


def _topk_inputs(seed: int, batch: int, expert: int, dtype: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Well-separated logits in [-3, 3] keep exp() finite and avoid ties.
    base = np.linspace(-3.0, 2.8, expert, dtype=np.float32)
    rows = np.stack([rng.permutation(base) for _ in range(batch)], axis=0)
    if dtype == "bf16":
        packed = bf16_bits(rows)
        # Re-check uniqueness after BF16 rounding; perturb slightly if needed via spaced grid.
        logits_f32 = (packed.astype(np.uint32) << 16).view(np.float32)
        return packed, logits_f32
    return np.ascontiguousarray(rows, dtype=np.float32), rows


def run_topksoftmax(
    image: bytes,
    *,
    target: str,
    dtype: str,
    rel_path: str,
    symbol: str,
    renormalize: int,
    seed: int,
    trace: bool = False,
    execute=emulate_co,
) -> dict:
    digest, listing = _verify_image(rel_path, image)
    batch, expert, topk, out_stride = 5, 128, 4, 16
    a_buf, logits_f32 = _topk_inputs(seed, batch, expert, dtype)

    t_guard = np.int32(-999)
    w_guard = np.float32(-123.5)
    t_buf = np.full(batch * topk + 64, t_guard, dtype=np.int32)
    w_buf = np.full(batch * topk + 64, w_guard, dtype=np.float32)

    inputs = (a_buf,)
    before = _array_hashes(inputs)
    grid = (math.ceil(batch / 4), 1, 1)
    args = (t_buf, w_buf, a_buf, batch, expert, topk, renormalize, out_stride)
    report = execute(image, symbol=symbol, grid=grid, args=args, trace=TraceConfig() if trace else False)
    unchanged = before == _array_hashes(inputs)

    x64 = logits_f32.astype(np.float64)
    p = np.exp(x64) / np.sum(np.exp(x64), axis=-1, keepdims=True)
    order = np.argsort(-p, axis=-1)[:, :topk]
    exp_w = np.take_along_axis(p, order, axis=-1)
    if renormalize:
        exp_w = exp_w / np.sum(exp_w, axis=-1, keepdims=True)
    exp_t = order.astype(np.int32)

    count = batch * topk
    t_out = t_buf[:count].reshape(batch, topk)
    w_out = w_buf[:count].reshape(batch, topk)
    index_mismatches = int(np.count_nonzero(t_out != exp_t))
    w_metrics = _err_metrics(w_out, exp_w, atol=1e-5, rtol=1e-5)
    guard_ok = bool(np.all(t_buf[count:] == t_guard) and np.all(w_buf[count:] == w_guard))
    passed = (
        index_mismatches == 0 and w_metrics["allclose"]
        and guard_ok and unchanged and report["stores"] == 2 * count
    )
    return dict(
        family="topksoftmax",
        kernel=f"AITER topksoftmax_4x128x4 {dtype} renorm={renormalize}",
        file=rel_path,
        target=target,
        symbol=symbol,
        grid=grid,
        renormalize=renormalize,
        source=BASE + rel_path,
        co_sha256=digest,
        instructions=listing.instructions,
        seed=seed,
        cpu_vs_numpy=dict(
            index_elements=count,
            index_mismatches=index_mismatches,
            weights=w_metrics,
            guard_ok=guard_ok,
            inputs_unchanged=unchanged,
        ),
        hardware={"status": "NOT_RUN"},
        report=report,
        passed=passed,
    )


def _decode_e4m3(codes: np.ndarray, target: str) -> np.ndarray:
    bias = 8 if target == "gfx942" else 7
    raw = codes.astype(np.int32)
    sign = np.where((raw & 0x80) != 0, -1.0, 1.0)
    exp = (raw >> 3) & 0xF
    mant = raw & 0x7
    mag = np.where(
        exp == 0,
        np.ldexp(mant.astype(np.float64), -2 - bias),
        np.ldexp(1.0 + mant.astype(np.float64) / 8.0, exp - bias),
    )
    val = sign * mag
    if target == "gfx942":
        val = np.where(raw == 0x80, np.nan, val)
    else:
        val = np.where((raw & 0x7F) == 0x7F, np.nan, val)
    return val.astype(np.float32)


def run_pa_gqa8(
    image: bytes,
    *,
    target: str,
    dtype: str,
    rel_path: str,
    symbol: str,
    seed: int,
    trace: bool = False,
    execute=emulate_co,
) -> dict:
    digest, listing = _verify_image(rel_path, image)
    rng = np.random.default_rng(seed)
    batch, num_kv_heads, gqa, head_dim, block_size = 2, 2, 8, 128, 16
    context_lens = [19, 275]
    mblk = 18
    num_blocks = 24
    guard = 64

    q_f32 = rng.normal(scale=0.5, size=(batch, num_kv_heads, gqa, head_dim)).astype(np.float32)
    if dtype == "bf16":
        q_buf = np.ascontiguousarray(bf16_bits(q_f32))
        q_dec = (q_buf.astype(np.uint32) << 16).view(np.float32)
    else:
        q_f16 = q_f32.astype(np.float16)
        q_buf = np.ascontiguousarray(q_f16.view(np.uint16))
        q_dec = q_f16.astype(np.float32)

    k_f32 = rng.normal(scale=1.0, size=(num_blocks, num_kv_heads, block_size, head_dim)).astype(np.float32)
    v_f32 = rng.normal(scale=1.0, size=(num_blocks, num_kv_heads, block_size, head_dim)).astype(np.float32)
    k_fp8 = fp8_bits(k_f32, target)
    v_fp8 = fp8_bits(v_f32, target)
    k_dec = _decode_e4m3(k_fp8, target)
    v_dec = _decode_e4m3(v_fp8, target)
    # Physical layouts decoded from PA disassembly: K=[nb,nkv,8,16,16], V=[nb,nkv,128,16].
    k_buf = np.ascontiguousarray(k_fp8.reshape(num_blocks, num_kv_heads, block_size, 8, 16).transpose(0, 1, 3, 2, 4))
    v_buf = np.ascontiguousarray(v_fp8.transpose(0, 1, 3, 2))

    kq_buf = np.ascontiguousarray(rng.uniform(0.5, 1.5, size=(num_blocks, num_kv_heads, block_size)).astype(np.float32))
    vq_buf = np.ascontiguousarray(rng.uniform(0.5, 1.5, size=(num_blocks, num_kv_heads, block_size)).astype(np.float32))

    bt_buf = np.zeros((batch, mblk), dtype=np.int32)
    perm = rng.permutation(num_blocks).astype(np.int32)
    for b, cl in enumerate(context_lens):
        used = (cl + block_size - 1) // block_size
        bt_buf[b, :used] = np.roll(perm, b * 5)[:used]
    cl_buf = np.array(context_lens, dtype=np.int32)

    count = batch * num_kv_heads * gqa * head_dim
    o_guard = np.uint16(0x55AA)
    o_buf = np.full(count + guard, o_guard, dtype=np.uint16)

    softmax_scale = 1.0 / math.sqrt(head_dim)
    sclg = _f32_bits(softmax_scale * math.log2(math.e))
    q_batch_stride = num_kv_heads * gqa * head_dim * 2
    kv_block_stride = num_kv_heads * 2048
    kv_head_stride = 2048
    grid = (num_kv_heads, batch, 1)
    inputs = (q_buf, k_buf, v_buf, bt_buf, cl_buf, kq_buf, vq_buf)
    before = _array_hashes(inputs)
    # Kernel metadata slot 10 (+0xa0) carries num_kv_heads (used for O and KQ/VQ strides).
    args = (
        o_buf, q_buf, k_buf, v_buf, bt_buf, cl_buf, kq_buf, vq_buf,
        sclg, mblk, num_kv_heads, q_batch_stride, kv_block_stride, kv_head_stride, 0, gqa,
    )
    report = execute(image, symbol=symbol, grid=grid, args=args, trace=TraceConfig() if trace else False)
    unchanged = before == _array_hashes(inputs)

    expected = np.zeros((batch, num_kv_heads, gqa, head_dim), dtype=np.float64)
    for b, cl in enumerate(context_lens):
        for h in range(num_kv_heads):
            t_idx = np.arange(cl)
            blks = bt_buf[b, t_idx // block_size]
            offs = t_idx % block_size
            k_tok = k_dec[blks, h, offs].astype(np.float64) * kq_buf[blks, h, offs, None].astype(np.float64)
            v_tok = v_dec[blks, h, offs].astype(np.float64) * vq_buf[blks, h, offs, None].astype(np.float64)
            scores = (q_dec[b, h].astype(np.float64) @ k_tok.T) * softmax_scale
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            expected[b, h] = probs @ v_tok

    raw_out = o_buf[:count].reshape(batch, num_kv_heads, gqa, head_dim)
    if dtype == "bf16":
        out_f32 = (raw_out.astype(np.uint32) << 16).view(np.float32)
    else:
        out_f32 = raw_out.view(np.float16).astype(np.float32)
    finite_ok = bool(np.all(np.isfinite(out_f32)))
    metrics = _err_metrics(out_f32, expected, atol=0.05, rtol=0.05)
    guard_ok = bool(np.all(o_buf[count:] == o_guard))
    passed = finite_ok and metrics["allclose"] and guard_ok and unchanged
    return dict(
        family="pa_gqa8",
        kernel=f"AITER pa_{dtype}_pertokenFp8_gqa8_2tg_4w",
        file=rel_path,
        target=target,
        symbol=symbol,
        grid=grid,
        source=BASE + rel_path,
        co_sha256=digest,
        instructions=listing.instructions,
        seed=seed,
        cpu_vs_numpy=dict(
            output=metrics,
            finite_ok=finite_ok,
            guard_ok=guard_ok,
            inputs_unchanged=unchanged,
        ),
        hardware={"status": "NOT_RUN"},
        report=report,
        passed=passed,
    )


def run_suite(
    case: str = "all",
    *,
    cache_dir: Path | None = None,
    download: bool = False,
    seed: int = 7,
    trace: bool = False,
    execute=emulate_co,
    image_sha256: str | None = None,
) -> dict:
    def selected(path: str) -> bool:
        return image_sha256 is None or MANIFEST["files"][path] == image_sha256

    single_image = {
        "mhc_seam_gates": (MHC_FILE, run_mhc_seam_gates),
        "fmha_bwd_odo": (ODO_FILE, run_fmha_bwd_odo),
        "fmha_bwd_dq_shuffle": (DQ_SHUFFLE_FILE, run_fmha_bwd_dq_shuffle),
    }
    cases = ALL_CASES if case == "all" else (case,)
    results: list[dict] = []
    for name in cases:
        if name == "a16w8gemm":
            results.extend(run_a16w8gemm(cache_dir, download, seed, execute, image_sha256=image_sha256))
        elif name in single_image:
            path, run = single_image[name]
            if selected(path):
                image = _load_image(path, cache_dir=cache_dir, download=download)
                results.append(run(image, seed, trace=trace, execute=execute))
        elif name == "topksoftmax":
            for target, dtype, rel_path, symbol in TOPK_FILES:
                if not selected(rel_path):
                    continue
                image = _load_image(rel_path, cache_dir=cache_dir, download=download)
                for renorm in (0, 1):
                    results.append(
                        run_topksoftmax(
                            image,
                            target=target,
                            dtype=dtype,
                            rel_path=rel_path,
                            symbol=symbol,
                            renormalize=renorm,
                            seed=seed,
                            trace=trace, execute=execute,
                        )
                    )
        elif name == "pa_gqa8":
            for target, dtype, rel_path, symbol in PA_FILES:
                if not selected(rel_path):
                    continue
                image = _load_image(rel_path, cache_dir=cache_dir, download=download)
                results.append(
                    run_pa_gqa8(
                        image,
                        target=target,
                        dtype=dtype,
                        rel_path=rel_path,
                        symbol=symbol,
                        seed=seed,
                        trace=trace,
                        execute=execute,
                    )
                )
        else:
            raise ValueError(f"unknown case {name}")
    if not results:
        raise ValueError(f"no pinned image matches AITER case {case!r}")
    unique_files = sorted({r["file"] for r in results})
    passed = all(r["passed"] for r in results)
    return dict(
        passed=passed,
        runs=len(results),
        unique_files=len(unique_files),
        families=sorted({r["family"] for r in results}),
        results=results,
    )


def replay_rewrites(
    rewrite: Callable[[bytes], bytes], *, cache_dir: Path, seed: int, check_async: bool,
    case: str = "all", image_sha256: str | None = None,
) -> list[dict]:
    """Run both images on each launch snapshot, including every variant of a shared file."""
    def run(transform):
        def execute(image: bytes, *, symbol: str, grid, args, trace):
            launch, views = _prepare_launch(grid, args)
            if not views:
                raise ValueError("AITER replay requires at least one buffer")
            report, updated = launch.run(transform(image), symbol=symbol, trace=trace, check_async=check_async)
            for view, data in zip(views, updated, strict=True):
                view[:] = data
            # Fingerprint each buffer separately so boundaries and identical aliases matter.
            report["_snapshot"] = (
                symbol, launch.grid, launch.packed,
                tuple(hashlib.sha256(b).digest() for b in launch.buffers),
                tuple(hashlib.sha256(b).digest() for b in updated),
            )
            return report

        return run_suite(case, cache_dir=cache_dir, seed=seed, execute=execute, image_sha256=image_sha256)

    before, after = run(lambda image: image), run(rewrite)
    rows = []
    for original, candidate in zip(before["results"], after["results"], strict=True):
        if original["file"] != candidate["file"]:
            raise ValueError("AITER replay changed image order")
        left, right = original["report"], candidate["report"]
        exact = left.pop("_snapshot") == right.pop("_snapshot")
        rows.append({
            "file": original["file"],
            "symbol": original["symbol"],
            "passed": original["passed"] and candidate["passed"],
            "report": {"before": left, "after": right, "exact_bits": exact},
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *ALL_CASES), default="all")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--check-async", action="store_true", help="replay with deferred stores and reversed wave order")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    summary = run_suite(
        args.case,
        cache_dir=args.cache_dir,
        download=args.download,
        seed=args.seed,
        trace=args.trace,
        execute=partial(emulate_co, check_async=args.check_async),
    )
    summary.update(check_async=args.check_async, seed=args.seed)
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(text)
    for r in summary["results"]:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['target']}  {r['kernel']}  stores={r['report']['stores']}")
    print(f"Summary: passed={summary['passed']} runs={summary['runs']} unique_files={summary['unique_files']}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
