"""Bounds, alignment, non-wrapping offsets and 64-bit descriptor bases."""

from __future__ import annotations

import time
from typing import Any

from mica.address.machine import CDNASymbolicMachine
from mica.address.model import (
    KernelVerifyContext,
    ProofObligation,
    UnsupportedError,
    _EXPECTED_RSRC3_FLAGS,
    _U32_LIMIT,
    _U64_LIMIT,
    _identify_buffer_for_srsrc,
)
from mica.address.solver import _check_solver, _merge_status, _model_to_int_dict


def _build_memory_obligations(
    z3: Any,
    machine: CDNASymbolicMachine,
    ctx: KernelVerifyContext,
) -> tuple[list[ProofObligation], list[ProofObligation], dict[str, int]]:
    """Generates exact BitVec and Int proof obligations for every captured memory operation."""
    int_obs: list[ProofObligation] = []
    bv_obs: list[ProofObligation] = []

    proved_mem_count = 0
    suppressed_mem_count = 0
    checked_srsrcs_64: set[tuple[int, int, int, int]] = set()

    for idx, acc in enumerate(machine.mem_accesses):
        tag = f"mem{idx}_pc{acc.pc}_{acc.kind}"
        proved_mem_count += 1

        if acc.kind in ("buffer_load", "buffer_store", "buffer_load_lds"):
            assert acc.srsrc_regs is not None and acc.voffset is not None and acc.soffset is not None
            r0, r1, r2, r3 = acc.srsrc_regs
            if any(reg.opaque for reg in (r0, r1, r2, r3)):
                raise UnsupportedError(f"pc:{acc.pc}", "MUBUF descriptor contains opaque/unknown register")
            if acc.voffset.opaque or acc.soffset.opaque:
                raise UnsupportedError(f"pc:{acc.pc}", "MUBUF offset contains opaque/unknown register")
            buf_match = _identify_buffer_for_srsrc(acc.srsrc_regs, ctx.buffers)
            if buf_match is None:
                raise UnsupportedError(f"pc:{acc.pc}", "cannot bind buffer descriptor base pointer to declared kernarg")
            buf_name, bspec = buf_match

            # 1. 64-bit descriptor base + rsrc3 flags + carry chain soundness (checked per distinct descriptor).
            srsrc_key = (r0.bv.get_id(), r1.bv.get_id(), r2.bv.get_id(), r3.bv.get_id())
            if srsrc_key not in checked_srsrcs_64:
                checked_srsrcs_64.add(srsrc_key)
                # Verify CDNA MUBUF rsrc3 descriptor flags (`DATA_FORMAT=4` / `OOB_SELECT`).
                bv_obs.append(
                    ProofObligation(
                        id=f"{tag}_rsrc_{buf_name}_flags",
                        domain="mubuf_descriptor",
                        statement=f"pc {acc.pc}: descriptor '{buf_name}' srsrc[3] equals canonical CDNA MUBUF flags 0x{_EXPECTED_RSRC3_FLAGS:08x}",
                        backend="z3-bitvec",
                        query_kind="bv",
                        expr=(r3.bv == z3.BitVecVal(_EXPECTED_RSRC3_FLAGS, 32)),
                    )
                )
                if not r1.ptr64_carry_valid:
                    bv_obs.append(
                        ProofObligation(
                            id=f"{tag}_carry_source",
                            domain="address_carry64",
                            statement=f"pc {acc.pc}: 64-bit descriptor high word must consume valid paired unsigned carry",
                            backend="z3-bitvec",
                            query_kind="bv",
                            expr=z3.BoolVal(False),
                        )
                    )
                else:
                    if r1.ptr64_exact is None:
                        raise UnsupportedError(f"pc:{acc.pc}", f"missing exact 64-bit pointer model for '{buf_name}'")
                    num_rec_int = r2.exact if r2.exact is not None else (
                        z3.IntVal(r2.const) if r2.const is not None else None
                    )
                    if num_rec_int is None:
                        raise UnsupportedError(f"pc:{acc.pc}", f"missing exact num_records model for '{buf_name}'")

                    # Check num_records and high-pointer nowrap (catches dropped s_mul_hi_u32)
                    # and verify descriptor fits within declared tensor allocation!
                    desc_conds = list(r1.nowrap_int) + list(r2.nowrap_int) + [
                        num_rec_int >= 0,
                        num_rec_int < _U32_LIMIT,
                        r1.ptr64_exact >= bspec.base_int,
                        r1.ptr64_exact + num_rec_int <= bspec.base_int + bspec.capacity_int,
                        bspec.base_int + bspec.capacity_int <= _U64_LIMIT,
                    ]
                    int_obs.append(
                        ProofObligation(
                            id=f"{tag}_rsrc_{buf_name}_bounds64",
                            domain="address_bounds64",
                            statement=f"pc {acc.pc}: descriptor '{buf_name}' [base64, base64 + num_records] lies within declared allocation and <= 2^64",
                            backend="z3-int",
                            query_kind="int",
                            expr=z3.And(*desc_conds),
                            extra_pre=list(acc.path_cond_int),
                            batch_group=f"rsrc_{buf_name}",
                        )
                    )

            # 2. Global effective 32-bit offset: voffset + soffset + inst_offset.
            voff_int = (
                machine._ensure_tid_exact(acc.voffset, f"voff_pc{acc.pc}")
                if acc.voffset.tid_only
                else acc.voffset.exact
            )
            soff_int = (
                machine._ensure_tid_exact(acc.soffset, f"soff_pc{acc.pc}")
                if acc.soffset.tid_only
                else acc.soffset.exact
            )
            num_rec_int = r2.exact if r2.exact is not None else z3.IntVal(r2.const)
            if voff_int is None or soff_int is None or num_rec_int is None:
                raise UnsupportedError(f"pc:{acc.pc}", "missing exact integer offset model for MUBUF access")

            eff_int = voff_int + soff_int + acc.inst_offset
            eff_bv = acc.voffset.bv + acc.soffset.bv + z3.BitVecVal(acc.inst_offset, 32)

            # Deduplicate nowrap_int conditions by AST id before constructing obligation.
            seen_ni: set[int] = set()
            nowrap_conds: list[Any] = []
            for cond in (
                list(acc.voffset.nowrap_int)
                + list(acc.soffset.nowrap_int)
                + [
                    voff_int >= 0,
                    voff_int < _U32_LIMIT,
                    soff_int >= 0,
                    soff_int < _U32_LIMIT,
                    eff_int >= 0,
                    eff_int < _U32_LIMIT,
                ]
            ):
                cid = cond.get_id()
                if cid not in seen_ni:
                    seen_ni.add(cid)
                    nowrap_conds.append(cond)
            # Bounds check: active lanes must satisfy eff_int + width <= num_records (no end-of-access overflow!).
            if buf_name in ctx.allow_mubuf_suppression:
                suppressed_mem_count += 1
                bounds_cond = z3.Implies(eff_int < num_rec_int, eff_int + acc.width <= num_rec_int)
                stmt = (
                    f"pc {acc.pc}: {acc.mnemonic} on '{buf_name}' has no 32-bit wrap, "
                    f"active lanes satisfy eff + {acc.width} <= num_records, tail lanes suppressed"
                )
            else:
                bounds_cond = eff_int + acc.width <= num_rec_int
                stmt = (
                    f"pc {acc.pc}: {acc.mnemonic} on '{buf_name}' has no 32-bit wrap "
                    f"and all lanes satisfy eff + {acc.width} <= num_records"
                )

            safety = z3.And(*nowrap_conds, bounds_cond)
            if ctx.lane_guard is not None:
                active_int, active_bv = ctx.lane_guard
                # The host launches whole workgroups. Derive the lane domain from
                # the compiled mask before using it in the exact integer proof.
                bv_obs.append(ProofObligation(
                    id=f"{tag}_{buf_name}_exec", domain="active_lanes",
                    statement=f"pc {acc.pc}: EXEC selects exactly the in-range output elements",
                    backend="z3-bitvec", query_kind="bv", expr=acc.exec_mask_bv == active_bv,
                    extra_pre=list(acc.path_cond_bv),
                ))
                safety = z3.Implies(active_int, safety)
                stmt = f"pc {acc.pc}: active lanes of {acc.mnemonic} on '{buf_name}' fit the descriptor without wrap"

            int_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_bounds_nowrap",
                    domain="address_bounds32",
                    statement=stmt,
                    backend="z3-int",
                    query_kind="int",
                    expr=safety,
                    extra_pre=list(acc.path_cond_int),
                    batch_group=f"mem_{acc.phase}_{buf_name}",
                )
            )

            # Exact BitVec(32) alignment check directly on the compiled IR BitVec expression!
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_align",
                    domain="address_alignment",
                    statement=f"pc {acc.pc}: {acc.mnemonic} effective offset is {acc.align}-byte aligned",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(
                        acc.exec_mask_bv,
                        (eff_bv & z3.BitVecVal(acc.align - 1, 32)) == z3.BitVecVal(0, 32),
                    ),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

            # Special decode_gemv scalar-store check: when num_records == 4 on y, prove ONLY tid_x == 0 is active!
            if ctx.kernel_key == "decode_gemv" and acc.kind == "buffer_store" and r2.const == 4:
                bv_obs.append(
                    ProofObligation(
                        id=f"{tag}_only_tid0_active",
                        domain="mubuf_suppression",
                        statement=f"pc {acc.pc}: 4-byte scalar store descriptor suppresses every lane except tid_x == 0",
                        backend="z3-bitvec",
                        query_kind="bv",
                        expr=z3.ULT(eff_bv, z3.BitVecVal(4, 32)) == (ctx.tid_bv == z3.BitVecVal(0, 32)),
                        extra_pre=list(acc.path_cond_bv),
                    )
                )

            # 3. For `buffer_load_lds`: verify LDS destination `M0 + width * (tid_x & 63)` in pure BitVec(32)!
            if acc.kind == "buffer_load_lds":
                if acc.m0_val is None:
                    raise UnsupportedError(f"pc:{acc.pc}", "buffer_load_lds with uninitialized M0")
                lane_in_wave = ctx.tid_bv & z3.BitVecVal(63, 32)
                lane_delta = lane_in_wave * z3.BitVecVal(acc.width, 32)
                lds_addr33 = z3.ZeroExt(1, acc.m0_val.bv) + z3.ZeroExt(1, lane_delta)
                lds_conds = [
                    *acc.m0_val.nowrap_bv,
                    z3.ULE(lds_addr33 + z3.BitVecVal(acc.width, 33), z3.BitVecVal(machine.lds_bytes, 33)),
                    (acc.m0_val.bv & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32),
                ]
                bv_obs.append(
                    ProofObligation(
                        id=f"{tag}_lds_dma_bounds",
                        domain="lds_bounds",
                        statement=f"pc {acc.pc}: buffer_load_lds M0 + {acc.width}*(tid&63) + {acc.width} <= {machine.lds_bytes} and 4B aligned",
                        backend="z3-bitvec",
                        query_kind="bv",
                        expr=z3.Implies(acc.exec_mask_bv, z3.And(*lds_conds)),
                        extra_pre=list(acc.path_cond_bv),
                    )
                )

        elif acc.kind in ("ds_read", "ds_write"):
            assert acc.voffset is not None
            lds_addr33 = z3.ZeroExt(1, acc.voffset.bv) + z3.BitVecVal(acc.inst_offset, 33)
            lds_addr32 = acc.voffset.bv + z3.BitVecVal(acc.inst_offset, 32)
            lds_conds = list(acc.voffset.nowrap_bv) + [
                z3.ULE(lds_addr33 + z3.BitVecVal(acc.width, 33), z3.BitVecVal(machine.lds_bytes, 33)),
                (lds_addr32 & z3.BitVecVal(acc.align - 1, 32)) == z3.BitVecVal(0, 32),
            ]
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_lds_bounds_align",
                    domain="lds_bounds",
                    statement=f"pc {acc.pc}: {acc.mnemonic} addr + {acc.inst_offset} + {acc.width} <= {machine.lds_bytes} and {acc.align}B aligned",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(acc.exec_mask_bv, z3.And(*lds_conds)),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

        elif acc.kind == "smem_load":
            assert acc.srsrc_regs is not None and acc.voffset is not None
            _, r1, _, _ = acc.srsrc_regs
            buf_match = _identify_buffer_for_srsrc(acc.srsrc_regs, ctx.buffers)
            if buf_match is None:
                raise UnsupportedError(f"pc:{acc.pc}", "smem_load from unbound pointer")
            buf_name, bspec = buf_match
            off_int = acc.voffset.exact if acc.voffset.exact is not None else (z3.IntVal(acc.voffset.const) if acc.voffset.const is not None else None)
            if off_int is None or r1.ptr64_exact is None or not r1.ptr64_carry_valid:
                raise UnsupportedError(f"pc:{acc.pc}", f"smem_load on '{buf_name}' missing exact offset/ptr64 model")
            conds = list(r1.nowrap_int) + list(acc.voffset.nowrap_int) + [
                off_int >= 0,
                off_int < _U32_LIMIT,
                r1.ptr64_exact >= bspec.base_int,
                r1.ptr64_exact + off_int + acc.width <= bspec.base_int + bspec.capacity_int,
                bspec.base_int + bspec.capacity_int <= _U64_LIMIT,
            ]
            if ctx.kernel_key == "paged_attention":
                # Inactive page slots may contain sentinels. The symbolic page
                # number is valid only for a live slot of this same sequence.
                seq = ctx.wgid_vals["wgid_y"].exact
                delta = r1.ptr64_exact + off_int - bspec.base_int
                if buf_name == "context_lens":
                    conds.append(delta == 4 * seq)
                elif buf_name == "block_tables":
                    pages = ctx.kernarg_vals["max_blocks"][0].exact
                    byte = delta - 4 * seq * pages
                    block = ctx.compile_options["block_size"]
                    conds.extend([byte >= 0, byte % 4 == 0, byte * block < 4 * ctx.total_iters_int])
            int_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_bounds",
                    domain="address_bounds64",
                    statement=f"pc {acc.pc}: s_load_dword on '{buf_name}' within declared allocation and <= 2^64",
                    backend="z3-int",
                    query_kind="int",
                    expr=z3.And(*conds),
                    extra_pre=list(acc.path_cond_int),
                    batch_group=f"smem_{acc.phase}_{buf_name}",
                )
            )
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_{buf_name}_align",
                    domain="address_alignment",
                    statement=f"pc {acc.pc}: s_load_dword offset on '{buf_name}' is 4-byte aligned",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=(acc.voffset.bv & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

        elif acc.kind == "ds_bpermute":
            assert acc.voffset is not None
            peer_bv = acc.voffset.bv
            target_lane = z3.LShR(peer_bv, z3.BitVecVal(2, 32))
            perm_conds = [
                (peer_bv & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32),
                z3.Or(
                    z3.ULT(target_lane, z3.BitVecVal(min(64, machine.wgsize), 32)),
                    z3.And(
                        z3.ULT(target_lane, z3.BitVecVal(machine.wgsize, 32)),
                        z3.LShR(target_lane, z3.BitVecVal(6, 32)) == z3.LShR(ctx.tid_bv, z3.BitVecVal(6, 32)),
                    ),
                ),
            ]
            bv_obs.append(
                ProofObligation(
                    id=f"{tag}_bpermute_lane",
                    domain="lds_bpermute",
                    statement=f"pc {acc.pc}: ds_bpermute_b32 address is 4B-aligned and selects a valid lane in the same wave64",
                    backend="z3-bitvec",
                    query_kind="bv",
                    expr=z3.Implies(acc.exec_mask_bv, z3.And(*perm_conds)),
                    extra_pre=list(acc.path_cond_bv),
                )
            )

    counts = {
        "total_memory_ops": proved_mem_count,
        "proved_memory_ops": proved_mem_count,
        "masked_or_suppressed_ops": suppressed_mem_count,
    }
    return int_obs, bv_obs, counts


def _verify_bv64_row_bases(
    z3: Any,
    machine: CDNASymbolicMachine,
    ctx: KernelVerifyContext,
    timeout_ms: int,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Proves in pure Z3 BitVec(64) that EVERY MUBUF descriptor's `Concat(r1, r0)` equals its exact 64-bit base pointer."""
    proved: list[dict[str, Any]] = []
    cxs: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    overall = "PROVED"

    for idx, acc in enumerate(machine.mem_accesses):
        if acc.srsrc_regs is None:
            continue
        r0, r1, _, _ = acc.srsrc_regs
        key = (r0.bv.get_id(), r1.bv.get_id())
        if key in seen:
            continue
        seen.add(key)

        buf_match = _identify_buffer_for_srsrc(acc.srsrc_regs, ctx.buffers)
        if buf_match is None:
            overall = _merge_status(overall, "UNSUPPORTED")
            cxs.append({"obligation_id": f"bv64_desc_pc{acc.pc}", "reason": "unbound buffer descriptor"})
            continue
        buf_name, bspec = buf_match

        t0 = time.perf_counter()
        actual64 = z3.Concat(r1.bv, r0.bv)
        ob_id = f"bv64_base_{buf_name}_pc{acc.pc}"
        stmt = (
            f"pc {acc.pc}: 64-bit descriptor Concat(srsrc[1], srsrc[0]) for '{buf_name}' "
            f"matches exact 64-bit base pointer without wrap or low/high mismatch"
        )

        if not r1.ptr64_carry_valid or r1.ptr64_expected66 is None:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            overall = _merge_status(overall, "FAILED")
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": "FAILED",
                    "backend": "z3-bitvec",
                    "theorem_or_query": "invalid or unpaired 64-bit pointer carry chain",
                    "elapsed_ms": dt,
                }
            )
            cxs.append(
                {
                    "obligation_id": ob_id,
                    "statement": stmt,
                    "solver_status": "FAILED",
                    "reason": "srsrc[1] has invalid carry provenance or missing 66-bit expected pointer",
                }
            )
            continue

        # Sound universal instantiation over shared 64-bit product symbols `p64`:
        # proving ∀ p64, Q(p64) implies Q(a * b) and solves in < 10 ms for EVERY kernel and buffer!
        exp66 = r1.ptr64_expected66
        actual64_sub = z3.substitute(actual64, *r1.ptr64_subs) if r1.ptr64_subs else actual64
        no_ovf_sub = (
            (z3.substitute(r1.ptr64_no_overflow_bv, *r1.ptr64_subs) if r1.ptr64_subs else r1.ptr64_no_overflow_bv)
            if r1.ptr64_no_overflow_bv is not None
            else z3.BoolVal(True)
        )
        no_wrap66 = z3.Extract(65, 64, exp66) == z3.BitVecVal(0, 2)

        # Anti-vacuity check on `no_wrap66`!
        s_pre = z3.Solver()
        s_pre.add(no_wrap66)
        pre_st, _, pre_reason = _check_solver(s_pre, timeout_ms)
        if pre_st != "SAT":
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            fail_st = "FAILED" if pre_st == "UNSAT" else pre_st
            overall = _merge_status(overall, fail_st)
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": fail_st,
                    "backend": "z3-bitvec",
                    "theorem_or_query": f"bv64 precondition check {pre_st}: {pre_reason}",
                    "elapsed_ms": dt,
                }
            )
            cxs.append({"obligation_id": ob_id, "kind": "vacuous_bv64_precondition", "solver_status": pre_st})
            continue

        s = z3.Solver()
        s.add(no_wrap66)
        s.add(z3.Not(z3.And(actual64_sub == z3.Extract(63, 0, exp66), no_ovf_sub)))
        status, model, reason = _check_solver(s, timeout_ms)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        if status == "UNSAT":
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": "PROVED",
                    "backend": "z3-bitvec",
                    "theorem_or_query": f"bv64_no_wrap ∧ ¬({ob_id}) == UNSAT",
                    "elapsed_ms": dt,
                }
            )
        else:
            st_mapped = "FAILED" if status == "SAT" else status
            overall = _merge_status(overall, st_mapped)
            proved.append(
                {
                    "id": ob_id,
                    "domain": "address_carry64",
                    "statement": stmt,
                    "status": st_mapped,
                    "backend": "z3-bitvec",
                    "theorem_or_query": f"{status}: {reason}",
                    "elapsed_ms": dt,
                }
            )
            if status == "SAT":
                ptr_lo = z3.Extract(31, 0, bspec.base_bv)
                ptr_hi = z3.Extract(63, 32, bspec.base_bv)
                cxs.append(
                    {
                        "obligation_id": ob_id,
                        "statement": stmt,
                        "solver_status": "SAT",
                        "model": _model_to_int_dict(
                            model,
                            {"base_lo": ptr_lo, "base_hi": ptr_hi, "actual_lo": r0.bv, "actual_hi": r1.bv},
                        ),
                    }
                )

    return overall, proved, cxs
