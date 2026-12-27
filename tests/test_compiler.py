"""End-to-end compilation, ELF64 round-trip, and occupancy tests for `mica`."""

from __future__ import annotations

import pytest

from mica import CompileError, Args, Builder, KernelDef, audit_code_object, compile
from inference_bench.torch_op import LinearDispatcher
from kernels.decode_gemv import build_decode_gemv
from kernels.gemm_v1_naive import build_gemm_v1_naive
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, verify_gemm_lds_swizzle
from kernels.vadd import build_vadd


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_compile_all_kernels_and_round_trip_elf64(target: str) -> None:
    kernels = [
        build_vadd(target=target),
        build_gemm_v1_naive(target=target),
        build_gemm_v2_lds_mfma(target=target),
        build_gemm_v3_swizzle_db(target=target),
        build_decode_gemv(target=target),
    ]
    for kdef in kernels:
        compiled = compile(kdef)
        assert compiled.name == kdef.name
        assert compiled.target == target
        assert ".amdhsa_kernel" in compiled.asm
        assert ".amdgpu_metadata" in compiled.asm
        assert compiled.manifest["residency"]["wgs_per_cu"] >= 1

        # Verify zero fatal errors in standalone assembly audit.
        asm_audit = compiled.audit()
        fatal = [f for f in asm_audit["findings"] if f["severity"] == "Error"]
        assert not fatal, f"{kdef.name} produced fatal audit findings: {fatal}"

        # Emit native ELF64 .co binary and audit it back through the pure-Rust ELF reader.
        co = compiled.emit_co()
        assert co.startswith(b"\x7fELF")
        co_reports = audit_code_object(co, target_hint=target)
        assert len(co_reports) == 1
        assert co_reports[0]["kernel"] == kdef.name
        assert co_reports[0]["descriptor"] is not None


def test_gemm_v2_automatically_inserts_m0_to_lds_dma_nop() -> None:
    compiled = compile(build_gemm_v2_lds_mfma(target="gfx942"))
    # Two `set_m0` -> `buffer_load_lds` pairs must each receive an automatic `s_nop 0`.
    assert compiled.manifest["hazards_inserted"] >= 2
    assert "SALU_WRITE_M0_TO_LDS_DMA" in compiled.asm


def test_gemm_v3_swizzle_is_statically_bank_conflict_free() -> None:
    proof_cdna3 = verify_gemm_lds_swizzle(tile_m=128, tile_k=64, banks=32)
    proof_cdna4 = verify_gemm_lds_swizzle(tile_m=128, tile_k=64, banks=64)
    assert proof_cdna3.conflict_free, proof_cdna3.summary()
    assert proof_cdna4.conflict_free, proof_cdna4.summary()


def test_compiler_refuses_gfx950_only_op_on_gfx942() -> None:
    def bad_body(b: Builder) -> None:
        acc = b.a("acc", dwords=4, align=4)
        a = b.v("a", dwords=4, align=4)
        bm = b.v("bm", dwords=4, align=4)
        b.mfma("v_mfma_f32_16x16x128_f8f6f4", acc, a, bm, acc)
        b.endpgm()

    kdef = KernelDef("bad_cdna4_on_cdna3", Args(), bad_body, wgsize=64, target="gfx942")
    with pytest.raises(CompileError) as exc_info:
        compile(kdef)
    assert any(d["kind"] == "TargetUnsupported" for d in exc_info.value.diagnostics)


def test_compiler_refuses_cross_wavefront_lds_race_without_barrier() -> None:
    def racing_body(b: Builder) -> None:
        reg = b.alloc_lds("shared_tile", 4096)
        rsrc = b.srsrc("rsrc")
        b.emit("s_mov_b32", dsts=[rsrc.slice(0, 1)], srcs=[0])
        b.emit("s_mov_b32", dsts=[rsrc.slice(1, 1)], srcs=[0])
        b.emit("s_mov_b32", dsts=[rsrc.slice(2, 1)], srcs=[4096])
        b.emit("s_mov_b32", dsts=[rsrc.slice(3, 1)], srcs=[0x00020000])
        voff = b.v("voff")
        b.emit("v_lshlrev_b32", dsts=[voff], srcs=[4, b.tid_x])
        b.set_m0(0)
        b.buffer_load_lds(voff, rsrc, reg, dwords=1)
        b.wait_lds(reg)
        # BUG: Missing b.barrier() between wave DMA write and another wave's LDS read!
        out = b.v("out", dwords=4, align=4)
        b.ds_read(out, voff, reg, bytes_width=16)
        b.wait(out)
        # A second search must still reach the same producer.
        other = b.v("other", dwords=4, align=4)
        b.ds_read(other, voff, reg, bytes_width=16)
        b.wait(other)
        b.endpgm()

    kdef = KernelDef("racing_lds", Args(), racing_body, wgsize=256, target="gfx942")
    with pytest.raises(CompileError) as exc_info:
        compile(kdef)
    assert sum(d["kind"] == "LdsRace" for d in exc_info.value.diagnostics) == 2


def test_inference_dispatcher_switches_decode_vs_prefill_and_batch_invariant() -> None:
    dyn = LinearDispatcher(target="gfx942", decode_threshold=16, batch_invariant=False)
    assert dyn.select(1, 4096, 4096).regime == "decode_memory_bound"
    assert dyn.select(16, 4096, 4096).regime == "decode_memory_bound"
    assert dyn.select(64, 4096, 4096).regime == "prefill_compute_bound"

    det = LinearDispatcher(target="gfx942", decode_threshold=16, batch_invariant=True)
    assert det.select(1, 4096, 4096).kernel.name == det.select(4096, 4096, 4096).kernel.name


def test_swizzle_model_uses_workgroup_and_tile_bounds():
    report = verify_gemm_lds_swizzle(wgsize=192)
    assert len(report.phase_details) == 192 // report.phase_lanes
    with pytest.raises(ValueError, match="exceed"):
        verify_gemm_lds_swizzle(tile_n=16)
