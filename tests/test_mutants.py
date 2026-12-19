"""Mutation testing (negative controls) for the independent wait verifier and static auditor.

Injects concrete real-world CDNA assembly bugs into clean compiled kernels and asserts that
the independent Rust verification passes detect 100% of injected defects:
1. Weakening `s_waitcnt vmcnt(N)` by +1 (off-by-one load wait)
2. Weakening `s_waitcnt lgkmcnt(N)` by +1 (MFMA reading uncovered LDS loads)
3. Deleting `s_nop 0` between SALU `m0` write and VMEM-to-LDS DMA
4. Dropping `s_waitcnt` before `s_barrier` while an LDS DMA is still in flight
5. Injecting an unwaited dead `buffer_load_dword` overwritten by VALU (WAW hazard)
6. Injecting a 32-bit `s_mul_i32` base offset without `s_mul_hi_u32` (4 GiB wraparound)
7. Injecting round-toward-zero conversions (`v_cvt_pkrtz_f16_f32` / unguarded `v_cvt_i32_f32`)
"""

from __future__ import annotations

import re

from mica import audit_asm, compile
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.vadd import build_vadd


def _weaken_first_wait(asm: str, counter: str) -> str:
    """Increases the first `<counter>(N)` occurrence by +1 (weakening the wait)."""
    pattern = re.compile(rf"{counter}\((\d+)\)")

    def repl(m: re.Match[str]) -> str:
        return f"{counter}({int(m.group(1)) + 1})"

    mutated, count = pattern.subn(repl, asm, count=1)
    assert count == 1, f"expected at least one {counter}(N) in assembly"
    return mutated


def test_mutant_weakened_vmcnt_in_vadd_is_caught() -> None:
    clean = compile(build_vadd(target="gfx942")).asm
    assert not [f for f in audit_asm(clean)["findings"] if f["severity"] == "Error"]

    # Weakening vmcnt(0) -> vmcnt(1) leaves the second buffer_load uncovered before v_add_f32.
    mutated = _weaken_first_wait(clean, "vmcnt")
    rep = audit_asm(mutated, target="gfx942", name="vadd_mut_vmcnt")
    assert any(f["kind"] == "WaitCount" for f in rep["findings"])


def test_mutant_weakened_lgkmcnt_before_mfma_is_caught() -> None:
    clean = compile(build_gemm_v2_lds_mfma(target="gfx942")).asm
    assert not [f for f in audit_asm(clean)["findings"] if f["severity"] == "Error"]

    # Weaken the lgkmcnt(0) before MFMA (skipping initial arg wait by mutating the last lgkmcnt).
    matches = list(re.finditer(r"lgkmcnt\((\d+)\)", clean))
    assert len(matches) >= 2
    m = matches[-1]
    val = int(m.group(1)) + 1
    mutated = clean[: m.start()] + f"lgkmcnt({val})" + clean[m.end() :]
    rep = audit_asm(mutated, target="gfx942", name="gemm_mut_lgkmcnt")
    assert any(f["kind"] == "WaitCount" for f in rep["findings"])


def test_mutant_dropped_m0_nop_before_lds_dma_is_caught() -> None:
    clean = compile(build_gemm_v2_lds_mfma(target="gfx942")).asm
    mutated = re.sub(r"^\ts_nop 0.*SALU_WRITE_M0_TO_LDS_DMA.*$", "", clean, count=1, flags=re.MULTILINE)
    assert mutated != clean
    rep = audit_asm(mutated, target="gfx942", name="gemm_mut_m0_hazard")
    assert any(
        f["kind"] == "Hazard" and "SALU_WRITE_M0_TO_LDS_DMA" in f["message"]
        for f in rep["findings"]
    )


def test_mutant_unwaited_lds_dma_before_barrier_is_caught() -> None:
    asm = """
        s_mov_b32 m0, 0
        s_nop 0
        buffer_load_dwordx4 v4, s[8:11], 0 offen lds
        buffer_load_dwordx4 v5, s[8:11], 0 offen lds
        s_waitcnt vmcnt(1)
        s_barrier
        s_endpgm
    """
    rep = audit_asm(asm, target="gfx942", name="mut_dma_barrier")
    assert any(f["kind"] == "WaitCount" and "LDS DMA" in f["message"] for f in rep["findings"])


def test_mutant_unwaited_dead_load_waw_overwrite_is_caught() -> None:
    asm = """
        buffer_load_dword v44, v11, s[32:35], 0 offen
        v_lshrrev_b32_e32 v44, 4, v0
        v_mul_i32_i24_e32 v3, 34, v44
        s_endpgm
    """
    rep = audit_asm(asm, target="gfx942", name="mut_waw")
    assert any(f["kind"] == "WaitCount" and "WAW" in f["message"] for f in rep["findings"])


def test_mutant_32bit_addr_overflow_and_truncating_cvt_are_caught() -> None:
    asm = """
        s_mul_i32 s61, s5, s72
        s_add_u32 s24, s61, s24
        s_addc_u32 s25, 0, s25
        v_cvt_pkrtz_f16_f32 v10, v12, v13
        v_cvt_i32_f32 v14, v15
        s_endpgm
    """
    rep = audit_asm(asm, target="gfx942", name="mut_addr_and_cvt")
    kinds = {f["kind"] for f in rep["findings"]}
    assert "AddrOverflow32" in kinds
    assert "TruncatingCvt" in kinds
