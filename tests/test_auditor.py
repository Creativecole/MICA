"""Tests for ELF64 binary auditing, Layout/Swizzle bank-conflict proofs, and Roofline parsing."""

from __future__ import annotations

from cdna_kit import (
    Layout,
    Swizzle,
    SwizzledLayout,
    analyze_lds_banks,
    audit_code_object,
    compile,
    compute_roofline,
    format_audit_markdown,
    parse_rocprofv3_csv,
)
from cdna_kit.roofline import MI300X_CEILING
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma


def test_naive_lds_stride_conflicts_and_swizzle_eliminates_conflicts() -> None:
    # 16 rows x 64 BF16 columns = 128 bytes/row = 32 dwords/row => stride hits the EXACT same bank!
    naive = Layout.row_major(16, 64)
    # 8 lanes reading column 0 of rows 0..7 as 16-byte chunks: every row lands on banks 0..3 => 8-way conflict!
    naive_offs = [naive.byte_offset(lane % 8, 0, elem_bytes=2) for lane in range(64)]
    rep_bad = analyze_lds_banks(naive_offs, banks=32, access_bytes=16, phase_lanes=32)
    assert not rep_bad.conflict_free
    assert rep_bad.max_way_conflict == 8

    # XOR swizzle (bits=3, base=4, shift=7) rotates each row by 16B (4 banks), yielding 0 conflicts!
    swz = SwizzledLayout(naive, Swizzle(bits=3, base=4, shift=7), elem_bytes=2)
    swz_offs = [swz.byte_offset(lane % 8, 0) for lane in range(64)]
    rep_good = analyze_lds_banks(swz_offs, banks=32, access_bytes=16, phase_lanes=32)
    assert rep_good.conflict_free
    assert rep_good.max_way_conflict == 1


def test_elf64_code_object_binary_audit_detects_injected_hazard_in_machine_code() -> None:
    # Compile GEMM v2 WITHOUT automatic hazard insertion so the ELF64 .co binary genuinely
    # contains raw machine code with a missing `s_nop 0` after `s_mov_b32 m0, ...`.
    compiled = compile(build_gemm_v2_lds_mfma(target="gfx942"), insert_hazards=False)
    co_bytes = compiled.emit_co()

    reports = audit_code_object(co_bytes)
    assert len(reports) == 1
    rep = reports[0]
    assert rep["decoded_ok"] is True
    assert rep["descriptor"]["lds_bytes"] == 64 * 32 * 2 + 32 * 64 * 2
    assert any(
        f["kind"] == "Hazard" and "SALU_WRITE_M0_TO_LDS_DMA" in f["message"]
        for f in rep["findings"]
    )
    md = format_audit_markdown(reports)
    assert "gemm_v2_lds_mfma" in md
    assert "SALU_WRITE_M0_TO_LDS_DMA" in md


def test_roofline_and_rocprofv3_csv_parser() -> None:
    pt_prefill = compute_roofline("gemm_8192", 8192, 8192, 8192, median_ms=1.5715, ceiling=MI300X_CEILING)
    assert pt_prefill.regime == "compute-bound"
    assert 695.0 < pt_prefill.tflops < 705.0

    pt_decode = compute_roofline("decode_m1", 1, 4096, 4096, median_ms=0.011, ceiling=MI300X_CEILING)
    assert pt_decode.regime == "memory-bound"
    assert pt_decode.effective_bw_gbs > 3000.0

    csv_sample = """Kernel_Name,SQ_WAVES,GRBM_GUI_ACTIVE,SQ_VALU_MFMA_BUSY_CYCLES,SQ_LDS_BANK_CONFLICT,TCC_HIT_sum,TCC_MISS_sum,SQ_WAIT_ANY,SQ_BUSY_CYCLES
gemm_v3_swizzle_db,3648,15433140,2158000000,0,801000,199000,23600,100000
"""
    summaries = parse_rocprofv3_csv(csv_sample)
    assert len(summaries) == 1
    s = summaries[0]
    assert s.kernel == "gemm_v3_swizzle_db"
    assert s.lds_bank_conflicts == 0.0
    assert 91.0 < s.xdl_pipe_busy_pct < 93.0
    assert 79.0 < s.l2_hit_rate_pct < 81.0
