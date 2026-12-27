"""Tests for Binary Rewriter 2.0: latency/pipe scheduling, static LDS conflict analysis, cross-BB wait sinking, and randomized fuzzing."""

from __future__ import annotations

import random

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
)
from kernels.decode_gemv import build_decode_gemv
from kernels.gemm_v1_naive import build_gemm_v1_naive
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.vadd import build_vadd
from mica import (
    analyze_binary,
    audit_code_object,
    compile,
    optimize_binary,
    reencode_text,
    roundtrip_co,
    verify_equivalence,
)
from mica.emu import bf16_bits, emulate_co


def _splice_text(template_co: bytes, body: str, target: str) -> bytes:
    """Replace template `.text` with assembled `body` padded with `s_code_end`."""
    rt = roundtrip_co(template_co)
    raw_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if any(ln.startswith(".L") for ln in raw_lines):
        # Canonical MICA listings name branch labels `.L<byte_offset>`.
        # Resolve symbolic `.L*` labels to exact offsets before strict re-encoding.
        offsets: dict[str, int] = {}
        cur = 0
        for ln in raw_lines:
            if ln.endswith(":"):
                offsets[ln[:-1]] = cur
            elif ln.startswith(("s_branch ", "s_cbranch_")):
                cur += 4
            else:
                cur += len(reencode_text(f"// {target}\n.text\n{ln}\n"))
        renamed = {k: f".L{v:x}" for k, v in offsets.items()}
        norm = []
        for ln in raw_lines:
            if ln.endswith(":") and ln[:-1] in renamed:
                norm.append(f"{renamed[ln[:-1]]}:")
            elif ln.startswith(("s_branch ", "s_cbranch_")):
                op, lbl = ln.split()
                norm.append(f"{op} {renamed[lbl]}")
            else:
                norm.append(ln)
        body = "\n".join(norm)
    code = reencode_text(f"// {target}\n.text\n{body}\n")
    assert len(code) <= len(rt.text), f"body ({len(code)}) exceeds template .text ({len(rt.text)})"
    padded = code + b"\x00\x00\x9f\xbf" * ((len(rt.text) - len(code)) // 4)
    return template_co[: rt.offset] + padded + template_co[rt.offset + len(rt.text) :]


def _make_bf16_buf(rng: np.random.Generator, count: int) -> np.ndarray:
    vals = rng.uniform(-1.0, 1.0, size=count).astype(np.float32)
    return bf16_bits(vals)


@pytest.mark.parametrize(
    "target,plain_expected_way",
    [
        ("gfx942", 16),
        ("gfx950", 8),
    ],
)
def test_static_lds_conflict_distinguishes_swizzled_vs_plain_gemm_v3(target: str, plain_expected_way: int):
    swz_def = build_gemm_v3_swizzle_db(swizzle=True, target=target)
    pln_def = build_gemm_v3_swizzle_db(swizzle=False, target=target)
    swz_co = compile(swz_def, verify_waits=True).emit_co()
    pln_co = compile(pln_def, verify_waits=True).emit_co()

    swz_lds = analyze_binary(swz_co)["metrics"]["lds_conflicts"]
    pln_lds = analyze_binary(pln_co)["metrics"]["lds_conflicts"]

    assert swz_lds["banks"] == (32 if target == "gfx942" else 64)
    assert swz_lds["total_ds_ops"] > 0
    assert swz_lds["unanalyzed_ds_ops"] == 0
    assert swz_lds["conflicted_ops"] == 0
    assert swz_lds["conflict_free_ops"] == swz_lds["analyzed_ds_ops"]
    assert swz_lds["max_way_conflict"] == 1

    assert pln_lds["total_ds_ops"] > 0
    assert pln_lds["unanalyzed_ds_ops"] == 0
    assert pln_lds["conflicted_ops"] == pln_lds["analyzed_ds_ops"]
    assert pln_lds["max_way_conflict"] == plain_expected_way

    # Cross-check static analysis against dynamic Wave64 emulator trace on a single tile.
    rng = np.random.default_rng(7)
    m, n, k = 128, 128, 128
    a = _make_bf16_buf(rng, m * k)
    b = _make_bf16_buf(rng, n * k)
    c_swz = np.zeros(m * n, dtype=np.float32)
    c_pln = np.zeros(m * n, dtype=np.float32)
    rep_swz = emulate_co(
        swz_co,
        symbol=swz_def.name,
        grid=gemm_v3_grid(m, n, k),
        args=(a.copy(), b.copy(), c_swz, m, n, k // 128, 2 * k),
        trace=True,
    )
    rep_pln = emulate_co(
        pln_co,
        symbol=pln_def.name,
        grid=gemm_v3_grid(m, n, k),
        args=(a.copy(), b.copy(), c_pln, m, n, k // 128, 2 * k),
        trace=True,
    )
    assert swz_lds["max_way_conflict"] == rep_swz["lds"]["max_way_conflict"]
    assert pln_lds["max_way_conflict"] == rep_pln["lds"]["max_way_conflict"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_static_lds_conflict_matches_gemm_v2_emulator(target: str):
    kdef = build_gemm_v2_lds_mfma(target=target)
    co = compile(kdef, verify_waits=True).emit_co()
    static_lds = analyze_binary(co)["metrics"]["lds_conflicts"]
    assert static_lds["total_ds_ops"] > 0
    assert static_lds["unanalyzed_ds_ops"] == 0

    rng = np.random.default_rng(11)
    m, n, k = 64, 64, 32
    a = _make_bf16_buf(rng, m * k)
    b = _make_bf16_buf(rng, n * k)
    c = np.zeros(m * n, dtype=np.float32)
    rep = emulate_co(
        co,
        symbol=kdef.name,
        grid=gemm_v2_grid(m, n, k),
        args=(a, b, c, m, n, k // 32, 2 * k),
        trace=True,
    )
    assert static_lds["max_way_conflict"] == rep["lds"]["max_way_conflict"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("shared_store", [False, True])
def test_cross_block_wait_sinks_into_only_consuming_branch_arm(target: str, shared_store: bool):
    # Neither arm begins with a wait or s_endpgm; only the fallthrough arm reads v5.
    template = compile(build_vadd(target=target), verify_waits=True).emit_co()
    body = """s_load_dwordx2 s[8:9], s[0:1], 0x0
        s_load_dwordx2 s[10:11], s[0:1], 0x8
        s_load_dword s12, s[0:1], 0x18
        s_waitcnt lgkmcnt(0)
        s_mov_b32 s4, s8
        s_mov_b32 s5, s9
        s_mov_b32 s6, 0x100
        s_mov_b32 s7, 0x20000
        s_mov_b32 s16, s10
        s_mov_b32 s17, s11
        s_mov_b32 s18, 0x100
        s_mov_b32 s19, 0x20000
        v_lshlrev_b32 v1, 2, v0
        buffer_load_dword v5, v1, s[4:7], 0 offen
        s_cmp_eq_u32 s12, 0
        s_waitcnt vmcnt(0)
        s_cbranch_scc1 .L20
        v_add_f32 v6, 1.0, v5
        s_branch .L30
.L20:
        v_mov_b32 v6, 2.0
        s_nop 0
.L30:
        buffer_store_dword v6, v1, s[16:19], 0 offen
        s_waitcnt vmcnt(0)
        s_endpgm"""
    if not shared_store:
        # Only the consuming arm stores. A common store could alias the input
        # on the bypass, even when the launch below uses disjoint arrays.
        store = "buffer_store_dword v6, v1, s[16:19], 0 offen"
        body = body.replace(store + "\n        s_waitcnt vmcnt(0)", "")
        body = body.replace("s_branch .L30", f"{store}\n        s_waitcnt vmcnt(0)\n        s_branch .L30")
    # Use a template with enough .text space (gemm_v2 has 7 kernel args).
    big_template = compile(build_gemm_v2_lds_mfma(target=target), verify_waits=True).emit_co()
    del template
    orig = _splice_text(big_template, body, target)
    opt = optimize_binary(orig)
    assert (opt.branch_waits_moved >= 1) == (not shared_store), opt
    assert verify_equivalence(orig, opt.rebuilt)["verified"] is True

    opt_asm = roundtrip_co(opt.rebuilt).assembly
    assert (opt_asm.index("s_cbranch_scc1") < opt_asm.index("s_waitcnt vmcnt(0)")) == (not shared_store)

    rng = np.random.default_rng(13)
    src = rng.normal(size=64).astype(np.float32)
    sym = build_gemm_v2_lds_mfma(target=target).name
    for flag in (0, 1):
        out_orig = np.zeros(64, dtype=np.float32)
        out_opt = np.zeros(64, dtype=np.float32)
        dummy = np.zeros(4, dtype=np.float32)
        emulate_co(orig, symbol=sym, grid=(1, 1, 1), args=(src.copy(), out_orig, dummy.copy(), flag, 0, 0, 0), check_async=True)
        emulate_co(opt.rebuilt, symbol=sym, grid=(1, 1, 1), args=(src.copy(), out_opt, dummy.copy(), flag, 0, 0, 0), check_async=True)
        assert np.array_equal(out_orig.view(np.uint8), out_opt.view(np.uint8))


def test_pipe_aware_scheduler_interleaves_mfma_and_valu():
    target = "gfx942"
    template = compile(build_gemm_v2_lds_mfma(target=target), verify_waits=True).emit_co()
    # Two independent MFMA ops separated from two independent VALU ops: the pipe-aware
    # scheduler moves independent VALU between the MFMAs to hide pipe occupancy.
    body = """v_accvgpr_write a0, 0
        v_accvgpr_write a4, 0
        v_mov_b32 v10, 0.5
        v_mov_b32 v11, 1.0
        v_mov_b32 v12, 2.0
        v_mov_b32 v13, 4.0
        v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
        v_mfma_f32_16x16x16_bf16 a[4:7], v[4:5], v[6:7], a[4:7]
        v_add_f32 v20, v10, v11
        v_add_f32 v21, v12, v13
        v_add_f32 v22, v20, v21
        s_endpgm"""
    orig = _splice_text(template, body, target)
    opt = optimize_binary(orig)
    assert opt.scheduled_ops_moved > 0, opt
    assert verify_equivalence(orig, opt.rebuilt)["verified"] is True
    asm = roundtrip_co(opt.rebuilt).assembly
    first_mfma = asm.index("v_mfma_f32_16x16x16_bf16 a[0:3]")
    second_mfma = asm.index("v_mfma_f32_16x16x16_bf16 a[4:7]")
    valu_ops = [
        asm.index(op)
        for op in ("v_mov_b32 v10", "v_mov_b32 v11", "v_mov_b32 v12", "v_mov_b32 v13", "v_add_f32 v20")
    ]
    assert any(first_mfma < pos < second_mfma for pos in valu_ops), asm


@pytest.mark.parametrize(
    "name,builder,target",
    [
        ("vadd", lambda: build_vadd(), "gfx942"),
        ("gemm_v1", lambda: build_gemm_v1_naive(), "gfx942"),
        ("gemm_v2", lambda: build_gemm_v2_lds_mfma(), "gfx942"),
        ("gemm_v3_swz", lambda: build_gemm_v3_swizzle_db(swizzle=True), "gfx942"),
        ("gemm_v3_plain", lambda: build_gemm_v3_swizzle_db(swizzle=False), "gfx942"),
        ("decode_gemv", lambda: build_decode_gemv(), "gfx942"),
        ("rmsnorm", lambda: build_rmsnorm(), "gfx942"),
        ("rope", lambda: build_rope(), "gfx942"),
        ("swiglu", lambda: build_swiglu(), "gfx942"),
        ("flash_attn", lambda: build_flash_attention(head_dim=64, causal=True), "gfx942"),
        ("paged_attn", lambda: build_paged_attention(head_dim=64), "gfx942"),
        ("fp8_splitk", lambda: build_gemm_fp8_splitk(target="gfx942"), "gfx942"),
        ("splitk_reduce", lambda: build_splitk_reduce(), "gfx942"),
        ("mxfp4_cdna4", lambda: build_gemm_mxfp4_cdna4(), "gfx950"),
        ("moe_router", lambda: build_moe_topk_router(), "gfx942"),
    ],
)
def test_all_15_kernels_rewriter_v2_no_stall_regression(name: str, builder, target: str):
    orig = compile(builder(), verify_waits=True).emit_co()
    m0 = analyze_binary(orig)["metrics"]
    opt = optimize_binary(orig)
    assert roundtrip_co(opt.rebuilt, target=target).rebuilt == opt.rebuilt
    assert verify_equivalence(orig, opt.rebuilt)["verified"] is True
    errors = [
        f
        for r in audit_code_object(opt.rebuilt, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert not errors, f"{name}: {errors}"
    m1 = analyze_binary(opt.rebuilt)["metrics"]
    assert m1["estimated_stall_cycles"] <= m0["estimated_stall_cycles"], (
        f"{name}: stall regressed {m0['estimated_stall_cycles']} -> {m1['estimated_stall_cycles']}"
    )
    assert "lds_conflicts" in m0
    assert m0["lds_conflicts"]["unanalyzed_ds_ops"] == 0, name


def test_randomized_binary_rewrite_fuzz_25():
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)
    templates = {
        "gfx942": compile(build_gemm_v2_lds_mfma(target="gfx942"), verify_waits=True).emit_co(),
        "gfx950": compile(build_gemm_v2_lds_mfma(target="gfx950"), verify_waits=True).emit_co(),
    }
    sym = build_gemm_v2_lds_mfma().name

    for trial in range(25):
        target = "gfx942" if trial % 2 == 0 else "gfx950"
        lines = [
            "s_load_dwordx2 s[8:9], s[0:1], 0x0",
            "s_load_dwordx2 s[10:11], s[0:1], 0x8",
            "s_load_dword s12, s[0:1], 0x18",
            "s_waitcnt lgkmcnt(0)",
            "s_mov_b32 s4, s8",
            "s_mov_b32 s5, s9",
            "s_mov_b32 s6, 0x100",
            "s_mov_b32 s7, 0x20000",
            "s_mov_b32 s16, s10",
            "s_mov_b32 s17, s11",
            "s_mov_b32 s18, 0x100",
            "s_mov_b32 s19, 0x20000",
            "v_lshlrev_b32 v1, 2, v0",
            "v_mov_b32 v10, 0.5",
            "v_mov_b32 v11, 1.0",
            "v_mov_b32 v12, 2.0",
            "v_mov_b32 v13, 4.0",
            "buffer_load_dword v5, v1, s[4:7], 0 offen",
        ]
        # Random independent ALU / optional DS / optional branch sequences.
        for j in range(rng.randint(2, 6)):
            op = rng.choice(["add", "mul", "nop"])
            dst = 10 + (j % 4)
            src = 10 + ((j + 1) % 4)
            if op == "add":
                lines.append(f"v_add_f32 v{dst}, v{dst}, v{src}")
            elif op == "mul":
                lines.append(f"v_mul_f32 v{dst}, 0.5, v{dst}")
            else:
                lines.append("s_nop 0")
        if rng.random() < 0.6:
            lines.extend([
                "s_cmp_eq_u32 s12, 0",
                "s_waitcnt vmcnt(0)",
                "s_cbranch_scc1 .L20",
                "v_add_f32 v14, v5, v10",
                "s_branch .L30",
                ".L20:",
                "v_add_f32 v14, v11, v12",
                ".L30:",
            ])
        else:
            lines.extend([
                "s_waitcnt vmcnt(0)",
                "v_add_f32 v14, v5, v10",
            ])
        lines.extend([
            "buffer_store_dword v14, v1, s[16:19], 0 offen",
            "s_waitcnt vmcnt(0)",
            "s_endpgm",
        ])

        orig = _splice_text(templates[target], "\n".join(lines), target)
        opt = optimize_binary(orig)
        assert verify_equivalence(orig, opt.rebuilt)["verified"] is True, f"trial {trial}"
        errors = [
            f
            for r in audit_code_object(opt.rebuilt, target_hint=target)
            for f in r["findings"]
            if f["severity"] == "Error"
        ]
        assert not errors, f"trial {trial}: {errors}"

        src_buf = np_rng.normal(size=64).astype(np.float32)
        dummy = np.zeros(4, dtype=np.float32)
        flag = trial % 2
        out_a = np.zeros(64, dtype=np.float32)
        out_b = np.zeros(64, dtype=np.float32)
        emulate_co(orig, symbol=sym, grid=(1, 1, 1), args=(src_buf.copy(), out_a, dummy.copy(), flag, 0, 0, 0), check_async=True)
        emulate_co(opt.rebuilt, symbol=sym, grid=(1, 1, 1), args=(src_buf.copy(), out_b, dummy.copy(), flag, 0, 0, 0), check_async=True)
        assert np.array_equal(out_a.view(np.uint8), out_b.view(np.uint8)), f"trial {trial} mismatch"
