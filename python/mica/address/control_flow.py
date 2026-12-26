"""Counted loops, guarded memory accesses and reconvergence in physical IR."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from mica.address.machine import CDNASymbolicMachine
from mica.address.model import (
    KernelVerifyContext,
    ProofObligation,
    SymVal,
    UnsupportedError,
    _U32_LIMIT,
)


def _find_counted_loops(instrs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Identifies one or more disjoint, non-nested natural counted loops in physical IR."""
    label_pos: dict[str, int] = {}
    for idx, ins in enumerate(instrs):
        lbl = ins.get("label")
        if lbl:
            label_pos[str(lbl)] = idx

    backedges: list[tuple[int, int, str, str]] = []
    for idx, ins in enumerate(instrs):
        mn = str(ins.get("mnemonic", "")).lower()
        if mn in ("s_branch", "s_cbranch_scc0", "s_cbranch_scc1") and ins.get("srcs"):
            src0 = ins["srcs"][0]
            if "Label" in src0:
                tgt = str(src0["Label"])
                if tgt in label_pos and label_pos[tgt] < idx:
                    backedges.append((label_pos[tgt], idx, mn, tgt))

    if not backedges:
        return []
    backedges.sort()
    for i in range(len(backedges) - 1):
        if backedges[i][1] >= backedges[i + 1][0]:
            raise UnsupportedError("cfg", "nested or overlapping backedges are unsupported")

    loops: list[dict[str, Any]] = []
    for header_idx, backedge_idx, backedge_mn, header_label in backedges:
        exit_branches: list[tuple[int, str, int, str]] = []
        execz_branches: dict[int, int] = {}
        for idx in range(header_idx + 1, backedge_idx):
            ins = instrs[idx]
            mn = str(ins.get("mnemonic", "")).lower()
            if "branch" in mn:
                src0 = ins["srcs"][0]
                if "Label" not in src0:
                    raise UnsupportedError(f"pc:{idx}", "non-label branch inside loop")
                tgt = str(src0["Label"])
                if tgt not in label_pos:
                    raise UnsupportedError(f"pc:{idx}", f"branch to unknown label '{tgt}'")
                tgt_idx = label_pos[tgt]
                if mn == "s_cbranch_execz" and idx < tgt_idx <= backedge_idx:
                    execz_branches[idx] = tgt_idx
                    continue
                if tgt_idx <= backedge_idx:
                    raise UnsupportedError(f"pc:{idx}", f"internal loop branch to '{tgt}' is unsupported")
                exit_branches.append((idx, mn, tgt_idx, tgt))

        if backedge_mn == "s_cbranch_scc0":
            epilogue_idx = backedge_idx + 1
        elif exit_branches:
            targets = {t for _, _, t, _ in exit_branches}
            if len(targets) != 1:
                raise UnsupportedError("cfg", "loop exits to multiple distinct labels")
            epilogue_idx = next(iter(targets))
        else:
            raise UnsupportedError("cfg", "unconditional backedge with no exit branch")

        loops.append(
            {
                "header_idx": header_idx,
                "header_label": header_label,
                "backedge_idx": backedge_idx,
                "backedge_mn": backedge_mn,
                "exit_branches": exit_branches,
                "execz_branches": execz_branches,
                "epilogue_idx": epilogue_idx,
                "label_pos": label_pos,
            }
        )
    return loops


Register = tuple[str, int]
_M0 = ("m0", 0)


def _registers(operands: Sequence[Mapping[str, Any]]) -> set[Register]:
    regs = set()
    for op in operands:
        if "Phys" in op:
            p = op["Phys"]
            regs.update((p["file"], p["start"] + i) for i in range(p["count"]))
        elif str(op.get("Named", "")).lower() == "m0":
            regs.add(_M0)
    return regs


def _collect_written_regs_in_range(
    instrs: Sequence[Mapping[str, Any]], start: int, end: int
) -> set[Register]:
    return {key for ins in instrs[start:end + 1] for key in _registers(ins.get("dsts", ()))}


def _segment_uses_defs(
    instrs: Sequence[Mapping[str, Any]], start: int, end: int
) -> tuple[set[Register], set[Register]]:
    """At a forward skip a definition kills the old value only on paths that execute it."""
    defined: set[Register] = set()
    exposed: set[Register] = set()
    skips: dict[str, set[Register]] = {}
    for ins in instrs[start:end + 1]:
        label = ins.get("label")
        if label in skips:
            defined.intersection_update(skips.pop(label))
        srcs = ins.get("srcs", ())
        reads = _registers(srcs)
        if any(m.get("Flag", "").lower() == "lds" for m in ins.get("mods", ())):
            reads.add(_M0)
        exposed.update(reads - defined)
        if ins.get("mnemonic", "").lower() == "s_cbranch_execz" and srcs:
            target = srcs[0].get("Label")
            if target:
                skips.setdefault(target, defined.copy()).intersection_update(defined)
        defined.update(_registers(ins.get("dsts", ())))
    for skipped in skips.values():
        defined.intersection_update(skipped)
    return exposed, defined


def _upward_exposed_uses(
    instrs: Sequence[Mapping[str, Any]], start: int, end: int
) -> set[Register]:
    return _segment_uses_defs(instrs, start, end)[0]


def _join_flags(state: CDNASymbolicMachine, other: CDNASymbolicMachine, pc: int) -> None:
    """Do not carry path-specific mask or carry provenance through a join."""
    if not state.exec_bv.eq(other.exec_bv):
        raise UnsupportedError(f"pc:{pc}", "EXEC differs between incoming paths")
    if (state.m0 is None) != (other.m0 is None) or (
        state.m0 is not None and other.m0 is not None and not state.m0.bv.eq(other.m0.bv)
    ):
        raise UnsupportedError(f"pc:{pc}", "M0 differs between incoming paths")
    if state.scc_kind != other.scc_kind or not state.scc_bv.eq(other.scc_bv) or state.last_add_lo is not other.last_add_lo:
        state.scc_kind = "unknown"
        state.scc_int = None
        state.scc_bv = state.z3.FreshBool("scc_join")
        state.last_add_lo = None
    if not state.vcc_bv.eq(other.vcc_bv):
        state.vcc_bv = state.z3.FreshBool("vcc_join")
    state.named_masks = {
        key: mask for key, mask in state.named_masks.items()
        if key in other.named_masks and mask.eq(other.named_masks[key])
    }


class ControlFlow:
    """Collect induction obligations and record accesses on the shared machine."""

    def __init__(self, ctx: KernelVerifyContext, machine: CDNASymbolicMachine) -> None:
        self.machine = machine
        self.ctx = ctx
        self.instrs = ctx.physical_program["instrs"]
        self.labels = {str(ins["label"]): i for i, ins in enumerate(self.instrs) if ins.get("label")}
        self.obligations: list[ProofObligation] = []
        self.witnesses: dict[str, Any] = {}
        self.epilogue_skips: dict[int, list[CDNASymbolicMachine]] = {}

    def execute(self) -> None:
        for pc, ins in enumerate(self.instrs[:-1]):
            if ins.get("mnemonic", "").lower() == "s_endpgm":
                raise UnsupportedError(f"pc:{pc}", "instructions after s_endpgm")
        if self.ctx.kernel_key == "paged_attention" and self.ctx.compile_options.get("page_loop"):
            self._paged_loop()
            return
        loops = _find_counted_loops(self.instrs)
        if not loops:
            self._exec_straight(self.machine, 0, len(self.instrs), "main")
            return
        bounds = self.ctx.loop_iters_list
        if bounds is None:
            bounds = [self.ctx.total_iters_int] * len(loops)
        if len(bounds) != len(loops) or any(it is None for it in bounds):
            raise UnsupportedError("loop", "counted loop encountered without declared total_iters bound")
        state, start = self.machine, 0
        for i, loop in enumerate(loops):
            limit = loops[i + 1]["header_idx"] if i + 1 < len(loops) else len(self.instrs)
            state, start = self._run_loop(state, loop, i, bounds[i], start, limit)
        self._exec_straight(state, start, len(self.instrs), "epilogue")

    def _paged_loop(self) -> None:
        """Prove one arbitrary guarded page, then apply counted induction to its tokens."""
        ins, ctx, state = self.instrs, self.ctx, self.machine
        z3 = state.z3
        header, inner, done = (self.labels.get(k, -1) for k in (".L_pa_page", ".L_pa_kv", ".L_pa_done"))
        if not 0 <= header < header + 5 < inner < done - 3 < len(ins) - 3:
            raise UnsupportedError("cfg", "missing paged decode loop boundaries")
        edge = done - 3
        expected = {
            header + 2: ("s_cbranch_scc1", ".L_pa_done"),
            header + 5: ("s_cbranch_scc1", ".L_pa_done"),
            edge: ("s_cbranch_scc0", ".L_pa_kv"),
            done - 1: ("s_branch", ".L_pa_page"),
        }
        branches = {}
        for pc, op in enumerate(ins):
            if "branch" in op["mnemonic"]:
                if len(op.get("srcs", ())) != 1:
                    raise UnsupportedError(f"pc:{pc}", "missing or ambiguous branch target")
                branches[pc] = (op["mnemonic"], op["srcs"][0].get("Label"))
        if branches != expected or any(
            ins[pc]["mnemonic"] != "s_cmp_ge_u32" or len(ins[pc].get("srcs", ())) != 2
            for pc in (header + 1, header + 4)
        ):
            raise UnsupportedError("cfg", "unrecognized page or token guard")
        self._exec_straight(state, 0, header, "prologue")
        page_op = ins[header + 1]["srcs"][0]
        step = ins[done - 2]
        stride = ctx.compile_options["split_kv"]
        if (page_op.get("Phys", {}).get("file") != "S" or step["mnemonic"] != "s_add_u32"
                or step["dsts"] != [page_op] or step["srcs"] != [page_op, {"Int": stride}]):
            raise UnsupportedError("cfg", "invalid page step")
        initial = state._read_operand(page_op, header)
        if initial.exact is None or initial.opaque:
            raise UnsupportedError("cfg", "unknown initial page")
        self.obligations.append(ProofObligation(
            id="page_start", domain="loop_invariant_base", backend="z3-int", query_kind="int",
            statement="first logical page equals the partition index",
            expr=z3.And(*initial.nowrap_int, initial.exact == ctx.wgid_vals["wgid_z"].exact)))
        written = _collect_written_regs_in_range(ins, header + 1, edge)
        if written & _registers([page_op]) or _M0 in written:
            raise UnsupportedError("cfg", "page index or M0 clobbered by token loop")
        # Overapproximate all backedge values, including empty partitions. No address
        # in the epilogue may depend on an unproved loop-carried register.
        for key in written:
            state.regs[key] = SymVal(bv=z3.FreshConst(z3.BitVecSort(32)), opaque=True)
        state.last_add_lo = None
        state.named_masks.clear()
        state.vcc_bv = z3.FreshBool()
        page = z3.Int("page_index")
        self.witnesses["page_index"] = page
        state._write_operand(page_op, SymVal(bv=z3.BitVec("page_index_bv", 32), exact=page), header)
        body = state.clone()
        path = [page >= 0, page < _U32_LIMIT]
        for pc in range(header + 1, header + 6):
            if pc in expected:
                if body.scc_int is None:
                    raise UnsupportedError("cfg", "non-exact page guard")
                path.append(z3.Not(body.scc_int))
            else:
                if pc == header + 3 and ins[pc]["mnemonic"] != "s_lshl_b32":
                    raise UnsupportedError("cfg", "invalid page offset")
                if ins[pc]["mnemonic"] == "s_cmp_ge_u32":
                    for j, op in enumerate(ins[pc]["srcs"]):
                        val = body._read_operand(op, pc)
                        if val.exact is None:
                            raise UnsupportedError("cfg", "opaque page bound")
                        self.obligations.append(ProofObligation(
                            id=f"guard_{pc}_{j}", domain="address_bounds32", backend="z3-int",
                            statement="page guard operands do not wrap", query_kind="int",
                            expr=z3.And(*val.nowrap_int, val.exact >= 0, val.exact < _U32_LIMIT),
                            extra_pre=list(path)))
                body.step(pc, ins[pc], phase="page_guard")
        block = ctx.compile_options["block_size"]
        limit = ctx.kernarg_vals["max_blocks"][0].exact
        remaining = ctx.total_iters_int - page * block
        self.obligations.append(ProofObligation(
            id="page_guards", domain="loop_termination", backend="z3-int", query_kind="int",
            statement="guards admit exactly the live logical pages",
            expr=z3.And(path[2] == (page < limit), z3.Implies(page < limit, path[3] == (remaining > 0))),
            extra_pre=path[:2]))
        count = z3.If(remaining < block, remaining, block)
        self.obligations.append(ProofObligation(
            id="page_progress", domain="loop_termination", backend="z3-int", query_kind="int",
            statement="live pages contain tokens and advance without wrap",
            expr=z3.And(count > 0, page + stride < _U32_LIMIT), extra_pre=path))
        first_ob, first_mem = len(self.obligations), len(state.mem_accesses)
        loop = dict(header_idx=inner, backedge_idx=edge, backedge_mn="s_cbranch_scc0",
                    exit_branches=[], epilogue_idx=edge + 1)
        post, _ = self._run_loop(body, loop, 0, count, header + 6, edge + 1)
        if not post.exec_bv.eq(state.exec_bv):
            raise UnsupportedError("cfg", "page iteration changes EXEC")
        for access in state.mem_accesses[first_mem:]:
            access.path_cond_int.extend(path)
        for ob in self.obligations[first_ob:]:
            if ob.query_kind == "int":
                ob.extra_pre = list(ob.extra_pre) + path
        self._exec_straight(state, done, len(ins), "epilogue")

    def _join_execz_skip(self, state: CDNASymbolicMachine, saved: CDNASymbolicMachine, pc_idx: int) -> None:
        _join_flags(state, saved, pc_idx)
        for key, value in list(state.regs.items()):
            old = saved.regs.get(key)
            if old is None:
                del state.regs[key]
            elif old.opaque != value.opaque or not old.bv.eq(value.bv):
                state.regs[key] = SymVal(bv=state.z3.FreshConst(state.z3.BitVecSort(32), "execz_join"), opaque=True)

    def _exec_straight(self, state: CDNASymbolicMachine, start: int, end: int, phase: str) -> None:
        instrs = self.instrs
        execz_joins = self.epilogue_skips
        if any(pc < start or pc >= end for pc in execz_joins):
            raise UnsupportedError("execz", "loop guard does not reconverge in the epilogue")
        for pc in range(start, end):
            if pc in execz_joins:
                for saved in execz_joins.pop(pc):
                    self._join_execz_skip(state, saved, pc)
            target_lbl = state.step(pc, instrs[pc], phase=phase)
            if target_lbl is not None:
                mn = str(instrs[pc].get("mnemonic", "")).lower()
                tgt_idx = self.labels.get(target_lbl)
                if mn == "s_cbranch_execz" and tgt_idx is not None and pc < tgt_idx <= end:
                    execz_joins.setdefault(tgt_idx, []).append(state.clone())
                    continue
                raise UnsupportedError(f"pc:{pc}", f"unexpected branch to '{target_lbl}' in {phase}")

        for saved in execz_joins.pop(end, []):
            self._join_execz_skip(state, saved, end)

    def _run_loop(
        self,
        cur_state: CDNASymbolicMachine,
        loop_info: dict[str, Any],
        loop_idx: int,
        loop_iters_expr: Any,
        seg_start: int,
        next_limit: int,
    ) -> tuple[CDNASymbolicMachine, int]:
        z3, ctx = self.machine.z3, self.ctx
        pfx = f"l{loop_idx}_" if loop_idx > 0 else ""
        instrs = self.instrs
        header_idx = loop_info["header_idx"]
        backedge_idx = loop_info["backedge_idx"]
        backedge_mn = loop_info["backedge_mn"]
        exit_branches = loop_info["exit_branches"]
        execz_branches = loop_info.get("execz_branches", {})
        epilogue_idx = loop_info["epilogue_idx"]

        zero_trip_exits: dict[int, list[tuple[CDNASymbolicMachine, list[Any], list[Any]]]] = {}
        loop_entry_path_int: list[Any] = []
        pro_execz: dict[int, list[CDNASymbolicMachine]] = {}
        for pc in range(seg_start, header_idx):
            if pc in pro_execz:
                for saved in pro_execz.pop(pc):
                    self._join_execz_skip(cur_state, saved, pc)
            target_lbl = cur_state.step(pc, instrs[pc], phase="prologue")
            if target_lbl is not None:
                mn = str(instrs[pc].get("mnemonic", "")).lower()
                tgt_idx = self.labels.get(target_lbl)
                if mn == "s_cbranch_execz" and tgt_idx is not None and pc < tgt_idx <= header_idx:
                    pro_execz.setdefault(tgt_idx, []).append(cur_state.clone())
                    continue
                if (mn == "s_cbranch_execz" and tgt_idx is not None and next_limit == len(instrs)
                        and backedge_idx < tgt_idx < next_limit and not exit_branches):
                    self.epilogue_skips.setdefault(tgt_idx, []).append(cur_state.clone())
                    continue
                if tgt_idx is not None and tgt_idx >= backedge_idx + 1 and mn in ("s_cbranch_scc0", "s_cbranch_scc1") and cur_state.scc_int is not None:
                    skip_cond = cur_state.scc_int if mn == "s_cbranch_scc1" else z3.Not(cur_state.scc_int)
                    if ctx.allow_zero_trip_loop:
                        zero_trip_exits.setdefault(tgt_idx, []).append((cur_state.clone(), [skip_cond], []))
                        loop_entry_path_int.append(z3.Not(skip_cond))
                        continue
                    if tgt_idx == epilogue_idx:
                        self.obligations.append(
                            ProofObligation(
                                id=f"{pfx}loop_prologue_skip_unreachable_pc{pc}",
                                domain="loop_termination",
                                statement=f"pc {pc}: prologue skip branch '{mn}' to epilogue is unreachable",
                                backend="z3-int",
                                query_kind="int",
                                expr=z3.Not(skip_cond),
                            )
                        )
                        continue
                raise UnsupportedError(f"pc:{pc}", f"unexpected branch '{target_lbl}' in prologue")
        for saved in pro_execz.pop(header_idx, []):
            self._join_execz_skip(cur_state, saved, header_idx)
        entry_state = cur_state.clone()

        written_in_loop = _collect_written_regs_in_range(instrs, header_idx + 1, backedge_idx)
        first_exit = min((pc for pc, _, _, _ in exit_branches), default=backedge_idx)
        _, killed_before_exit = _segment_uses_defs(instrs, header_idx + 1, first_exit)
        epilogue_exposed = _upward_exposed_uses(instrs, epilogue_idx, len(instrs) - 1) - killed_before_exit
        loop_live_in = _upward_exposed_uses(instrs, header_idx + 1, backedge_idx) | epilogue_exposed
        loop_carried_candidates = sorted(written_in_loop & loop_live_in)
        if _M0 in loop_carried_candidates:
            raise UnsupportedError("loop_iv:m0", "loop-carried M0 needs an explicit induction model")

        dry = entry_state.clone()
        dry_execz: dict[int, list[CDNASymbolicMachine]] = {}
        for pc in range(header_idx + 1, backedge_idx):
            if pc in dry_execz:
                for saved in dry_execz.pop(pc):
                    self._join_execz_skip(dry, saved, pc)
            ins = instrs[pc]
            mn = str(ins.get("mnemonic", "")).lower()
            if pc in execz_branches:
                dry_execz.setdefault(execz_branches[pc], []).append(dry.clone())
                continue
            if "branch" in mn:
                continue
            dry.step(pc, ins, phase="dry_pass", record_mem=False)

        for saved in dry_execz.pop(backedge_idx, []):
            self._join_execz_skip(dry, saved, backedge_idx)
        iter_int = z3.Int(f"{pfx}loop_iter")
        iter_bv = z3.BitVec(f"{pfx}loop_iter_bv", 32)
        self.witnesses[f"{pfx}loop_iter"] = iter_int

        iv_map: dict[tuple[str, int], tuple[SymVal, Any, Any]] = {}
        opaque_loop_carried: list[tuple[str, int]] = []
        for rkey in loop_carried_candidates:
            if rkey not in entry_state.regs:
                continue
            pre_v = entry_state.regs[rkey]
            post_v = dry.regs.get(rkey)
            if pre_v.opaque or post_v is None or post_v.opaque:
                opaque_loop_carried.append(rkey)
                continue
            if pre_v.exact is None or post_v.exact is None:
                raise UnsupportedError(f"loop_iv:{rkey[0]}{rkey[1]}", f"loop-carried register {rkey[0]}{rkey[1]} lacks exact affine model")
            delta_int = z3.simplify(post_v.exact - pre_v.exact)
            delta_bv = z3.simplify(post_v.bv - pre_v.bv)
            iv_map[rkey] = (pre_v, delta_int, delta_bv)

        if not iv_map:
            raise UnsupportedError("loop", "no induction variables discovered for loop")

        for rkey, (pre_v, delta_int, _) in iv_map.items():
            inv0 = pre_v.exact + z3.IntVal(0) * delta_int
            self.obligations.append(
                ProofObligation(
                    id=f"{pfx}loop_base_{rkey[0]}{rkey[1]}",
                    domain="loop_invariant_base",
                    statement=f"Loop base case: {rkey[0]}{rkey[1]} at iter=0 matches prologue exit state",
                    backend="z3-int",
                    query_kind="int",
                    expr=(pre_v.exact == inv0),
                    extra_pre=list(loop_entry_path_int),
                )
            )

        loop_state = entry_state.clone()
        for rkey in opaque_loop_carried:
            loop_state.regs[rkey] = SymVal(bv=z3.BitVec(f"{pfx}loop_opaque_{rkey[0]}{rkey[1]}", 32), exact=None, opaque=True)
        for rkey, (pre_v, delta_int, delta_bv) in iv_map.items():
            inv_exact = pre_v.exact + iter_int * delta_int
            inv_bv = pre_v.bv + iter_bv * delta_bv
            iv_align = pre_v.aligned_mod
            delta_mod = 1
            if z3.is_int_value(delta_int):
                dv = abs(int(delta_int.as_long()))
                delta_mod = (1 << ((dv & -dv).bit_length() - 1)) if dv else (1 << 30)
            elif ctx.kernel_key == "gemm_v1" and "ldb_dw" in delta_int.sexpr():
                delta_mod = 4
            loop_state.regs[rkey] = SymVal(
                bv=inv_bv,
                exact=inv_exact,
                tid_only=False,
                nowrap_int=list(pre_v.nowrap_int),
                nowrap_bv=list(pre_v.nowrap_bv),
                aligned_hi=inv_exact if pre_v.aligned_lo is None else None,
                aligned_mod=math.gcd(iv_align, delta_mod),
                aligned_lo=pre_v.aligned_lo,
            )

        path_int = list(loop_entry_path_int) + [iter_int >= 0, iter_int < loop_iters_expr]
        path_bv: list[Any] = []
        exit_branch_map = {pc: (mn, tgt_idx) for pc, mn, tgt_idx, _ in exit_branches}
        exit_by_target: dict[int, list[tuple[CDNASymbolicMachine, list[Any], list[Any]]]] = dict(zero_trip_exits)
        body_execz: dict[int, list[CDNASymbolicMachine]] = {}

        for pc in range(header_idx + 1, backedge_idx):
            if pc in body_execz:
                for saved in body_execz.pop(pc):
                    self._join_execz_skip(loop_state, saved, pc)
            if pc in exit_branch_map:
                bmn, tgt_idx = exit_branch_map[pc]
                if loop_state.scc_int is None:
                    raise UnsupportedError(f"pc:{pc}", f"loop exit branch '{bmn}' reads non-exact SCC")
                if bmn == "s_cbranch_scc1":
                    exit_cond_int, cont_cond_int = loop_state.scc_int, z3.Not(loop_state.scc_int)
                elif bmn == "s_cbranch_scc0":
                    exit_cond_int, cont_cond_int = z3.Not(loop_state.scc_int), loop_state.scc_int
                else:
                    raise UnsupportedError(f"pc:{pc}", f"unsupported loop exit branch '{bmn}'")
                exit_by_target.setdefault(tgt_idx, []).append((loop_state.clone(), list(path_int) + [exit_cond_int], list(path_bv)))
                path_int.append(cont_cond_int)
                continue
            target_lbl = loop_state.step(pc, instrs[pc], phase="loop_body", path_cond_int=path_int, path_cond_bv=path_bv)
            if target_lbl is not None:
                if pc in execz_branches:
                    body_execz.setdefault(execz_branches[pc], []).append(loop_state.clone())
                    continue
                raise UnsupportedError(f"pc:{pc}", f"unexpected internal branch to '{target_lbl}'")

        for saved in body_execz.pop(backedge_idx, []):
            self._join_execz_skip(loop_state, saved, backedge_idx)
        if backedge_mn == "s_cbranch_scc0":
            if loop_state.scc_int is None:
                raise UnsupportedError(f"pc:{backedge_idx}", "loop backedge 's_cbranch_scc0' reads non-exact SCC")
            cont_cond_int = z3.Not(loop_state.scc_int)
            exit_cond_int = loop_state.scc_int
            has_multi_exit = bool(exit_branches)
            exit_expr = (
                z3.Implies(exit_cond_int, iter_int + 1 == loop_iters_expr)
                if has_multi_exit
                else (exit_cond_int == (iter_int + 1 == loop_iters_expr))
            )
            self.obligations.append(
                ProofObligation(
                    id=f"{pfx}loop_exit_exact",
                    domain="loop_termination",
                    statement="Loop exit branch condition implies/equals iter + 1 == total_iters",
                    backend="z3-int",
                    query_kind="int",
                    expr=exit_expr,
                    extra_pre=list(path_int),
                )
            )
            if has_multi_exit:
                self.obligations.append(
                    ProofObligation(
                        id=f"{pfx}loop_backedge_bound",
                        domain="loop_termination",
                        statement="Continuing at loop backedge implies iter + 1 < total_iters",
                        backend="z3-int",
                        query_kind="int",
                        expr=(iter_int + 1 < loop_iters_expr),
                        extra_pre=list(path_int) + [cont_cond_int],
                    )
                )
            if ctx.kernel_key == "decode_gemv":
                for rkey, (pre_v, delta_int, _) in iv_map.items():
                    if rkey[0] == "V":
                        post_addr = loop_state.regs[rkey].exact
                        self.obligations.append(
                            ProofObligation(
                                id="decode_gemv_post_load_addr_nowrap_on_continue",
                                domain="address_bounds32",
                                statement="Post-load v_add_u32 addr never wraps 32 bits when loop continues",
                                backend="z3-int",
                                query_kind="int",
                                expr=z3.Implies(cont_cond_int, post_addr < _U32_LIMIT),
                                extra_pre=list(path_int),
                            )
                        )
            exit_by_target.setdefault(epilogue_idx, []).append((loop_state.clone(), list(path_int) + [exit_cond_int], list(path_bv)))
            backedge_path_int = list(path_int) + [cont_cond_int]
        elif backedge_mn == "s_branch":
            self.obligations.append(
                ProofObligation(
                    id=f"{pfx}loop_backedge_bound",
                    domain="loop_termination",
                    statement="Reaching loop backedge implies iter + 1 < total_iters",
                    backend="z3-int",
                    query_kind="int",
                    expr=(iter_int + 1 < loop_iters_expr),
                    extra_pre=list(path_int),
                )
            )
            backedge_path_int = list(path_int)
        else:
            raise UnsupportedError(f"pc:{backedge_idx}", f"unsupported backedge '{backedge_mn}'")

        if not loop_state.exec_bv.eq(entry_state.exec_bv):
            raise UnsupportedError("loop_backedge:exec", "EXEC mask changed across loop backedge without restoring entry value")

        for rkey, (pre_v, delta_int, _) in iv_map.items():
            post_sym = loop_state.regs[rkey]
            if post_sym.opaque or post_sym.exact is None:
                raise UnsupportedError(f"loop_step:{rkey[0]}{rkey[1]}", f"induction variable {rkey[0]}{rkey[1]} became opaque or non-exact at backedge")
            inv_next = pre_v.exact + (iter_int + 1) * delta_int
            step_conds = [post_sym.exact == inv_next] + list(post_sym.nowrap_int)
            self.obligations.append(
                ProofObligation(
                    id=f"{pfx}loop_step_{rkey[0]}{rkey[1]}",
                    domain="loop_invariant_step",
                    statement=f"Loop inductive step: {rkey[0]}{rkey[1]} at backedge equals inv(iter + 1) with no intermediate wrap",
                    backend="z3-int",
                    query_kind="int",
                    expr=z3.And(*step_conds) if len(step_conds) > 1 else step_conds[0],
                    extra_pre=backedge_path_int,
                )
            )

        # Handle single exit target vs multiple drain arms reconverging at a post-loop label.
        def _check_join(states: list[tuple[CDNASymbolicMachine, list[Any], list[Any]]], read_start: int) -> CDNASymbolicMachine:
            reads = _upward_exposed_uses(instrs, read_start, len(instrs) - 1)
            base_st = states[0][0].clone()
            for ex_idx, (other_st, _, _) in enumerate(states[1:], start=1):
                _join_flags(base_st, other_st, read_start)
                for rkey in sorted(reads):
                    in0, in1 = rkey in base_st.regs, rkey in other_st.regs
                    if in0 != in1:
                        raise UnsupportedError(f"epilogue_join:{rkey[0]}{rkey[1]}", f"exit #{ex_idx} disagrees on initialization of {rkey[0]}{rkey[1]}")
                    if in0 and in1:
                        v0, v1 = base_st.regs[rkey], other_st.regs[rkey]
                        if v0.opaque != v1.opaque or (not v0.opaque and not v0.bv.eq(v1.bv)):
                            base_st.regs[rkey] = SymVal(
                                bv=z3.FreshConst(z3.BitVecSort(32), f"epilogue_join_{rkey[0]}{rkey[1]}"),
                                exact=None,
                                opaque=True,
                            )
            return base_st

        if len(exit_by_target) == 1:
            tgt_idx, states = next(iter(exit_by_target.items()))
            return _check_join(states, tgt_idx), tgt_idx

        # Multiple drain arms (e.g. gemm_v5 `.L_v5_drain0` / `.L_v5_drain1` -> `.L_v5_epi`).
        sorted_targets = sorted(exit_by_target)
        branch_targets: set[int] = set()
        for t_i, t_start in enumerate(sorted_targets):
            fallback_end = sorted_targets[t_i + 1] if t_i + 1 < len(sorted_targets) else next_limit
            for pc in range(t_start, fallback_end):
                if str(instrs[pc].get("mnemonic", "")).lower() == "s_branch":
                    lbl = str(instrs[pc]["srcs"][0]["Label"])
                    branch_targets.add(self.labels[lbl])
                    break
        if len(branch_targets) > 1:
            raise UnsupportedError("cfg", f"drain arms reconverge to multiple targets {sorted(branch_targets)}")
        reconv_pc = next(iter(branch_targets)) if branch_targets else next_limit
        arriving: list[tuple[CDNASymbolicMachine, list[Any], list[Any]]] = []
        for t_i, t_start in enumerate(sorted_targets):
            st = _check_join(exit_by_target[t_start], t_start)
            arm_limit = sorted_targets[t_i + 1] if t_i + 1 < len(sorted_targets) else reconv_pc
            drain_execz: dict[int, list[CDNASymbolicMachine]] = {}
            for pc in range(t_start, arm_limit):
                for saved in drain_execz.pop(pc, []):
                    self._join_execz_skip(st, saved, pc)
                mn = str(instrs[pc].get("mnemonic", "")).lower()
                if mn == "s_branch":
                    break
                tgt_lbl = st.step(pc, instrs[pc], phase=f"drain_{t_i}", path_cond_int=[], path_cond_bv=[])
                if tgt_lbl is not None:
                    tgt_idx = self.labels.get(tgt_lbl)
                    if mn == "s_cbranch_execz" and tgt_idx is not None and pc < tgt_idx <= arm_limit:
                        drain_execz.setdefault(tgt_idx, []).append(st.clone())
                        continue
                    raise UnsupportedError(f"pc:{pc}", f"unexpected branch '{tgt_lbl}' in drain arm")
            for saved in drain_execz.pop(arm_limit, []):
                self._join_execz_skip(st, saved, arm_limit)
            if drain_execz:
                raise UnsupportedError("execz", "drain guard does not reconverge before drain exit")
            arriving.append((st, [], []))
        # At reconvergence after multi-exit drain arms, any register written differently across arms is opaque.
        base_st = arriving[0][0]
        epi_reads = _upward_exposed_uses(instrs, reconv_pc, len(instrs) - 1)
        for other_st, _, _ in arriving[1:]:
            _join_flags(base_st, other_st, reconv_pc)
            for rkey in sorted(epi_reads):
                if (rkey in base_st.regs) != (rkey in other_st.regs):
                    raise UnsupportedError(f"pc:{reconv_pc}", f"drain arms disagree on initialization of {rkey}")
                if rkey in base_st.regs and rkey in other_st.regs:
                    v0, v1 = base_st.regs[rkey], other_st.regs[rkey]
                    if v0.opaque != v1.opaque or (not v0.opaque and not v0.bv.eq(v1.bv)):
                        base_st.regs[rkey] = SymVal(bv=z3.BitVec(f"drain_join_{rkey[0]}{rkey[1]}", 32), exact=None, opaque=True)
        return base_st, reconv_pc
