"""Independent concrete allocation check over post-wait, pre-allocation IR.

Virtual values and individual explicit registers occupy separate bit positions.
The CFG and queue analysis use no allocation-pass data other than the proposed
assignment. Only integers enter the generated ground Z3 constraints.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, NamedTuple

from mica import _native


class _Range(NamedTuple):
    file: str
    start: int
    width: int
    value: int | None
    mask: int

    def overlaps(self, other: _Range) -> bool:
        return (self.file == other.file and self.start < other.start + other.width
                and other.start < self.start + self.width)


def _tuple_alignment(file: str, width: int) -> int:
    if file == "S":
        if width >= 3:
            return 4
        if width == 2:
            return 2
    elif file in ("V", "A") and width >= 2:
        return 2
    return 1


def _bits(mask: int) -> Iterator[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class _Allocation:
    def __init__(self, program, claim):
        spec = json.loads(_native.target_spec_json(program["target"].lower()))
        self.caps = {q: int(spec[f"max_{q}"]) for q in ("lgkmcnt", "vmcnt")}
        self.limits = {f: int(spec[f"max_{f.lower()}gprs_per_wave"]) for f in "VSA"}
        self.constraints: list[str] = []
        self.values: list[_Range] = []
        self.entry = 0
        self.high = dict.fromkeys("VSA", 0)
        self.virtual = dict.fromkeys("VSA", 0)
        self.physical = dict.fromkeys("VSA", 0)
        self.base = {}
        self.spec = spec
        self.claim = claim
        assignments = {int(i): int(r) for i, r in claim["assignments"].items()}
        if len(assignments) != len(claim["assignments"]) or set(assignments) != set(range(len(program["values"]))):
            raise ValueError("assignments must cover the value table exactly")
        for i, v in enumerate(program["values"]):
            if v["id"] != i:
                raise ValueError(f"out-of-order virtual value {i}")
            file, width, align = v["file"], int(v["dwords"]), int(v["align"])
            start = assignments[i]
            if align <= 0 or align & (align - 1) or width <= 0:
                raise ValueError(f"invalid width or alignment for value {i}")
            self.range_constraints(file, start, width, align)
            if v.get("pinned") is not None:
                self.constraints.append(f"(= {start} {int(v['pinned'])})")
            self.values.append(_Range(file, start, width, i, 1 << i))
            self.virtual[file] |= 1 << i
            if v.get("entry_live"):
                self.entry |= 1 << i
        base = len(self.values)
        for file, count in self.limits.items():
            self.base[file] = base
            self.physical[file] = ((1 << count) - 1) << base
            base += count

    def range_constraints(self, file, start, width, align=1):
        if start < 0 or width <= 0:
            raise ValueError("invalid physical range")
        self.high[file] = max(self.high[file], start + width)
        self.constraints.append(f"(<= (+ {start} {width}) {self.limits[file]})")
        align = max(align, _tuple_alignment(file, width))
        if align > 1:
            self.constraints.append(f"(= (mod {start} {align}) 0)")

    def operand(self, op) -> _Range | None:
        if "Phys" in op:
            reg = op["Phys"]
            file, start, width = reg["file"], int(reg["start"]), int(reg["count"])
            if not 0 <= start < start + width <= self.limits[file]:
                raise ValueError("explicit register out of bounds")
            self.range_constraints(file, start, width)
            return _Range(file, start, width, None, ((1 << width) - 1) << (self.base[file] + start))
        if "Virt" in op or "VirtSlice" in op:
            part = op.get("VirtSlice")
            i = int(op["Virt"] if part is None else part["id"])
            if not 0 <= i < len(self.values):
                raise ValueError(f"unknown value {i}")
            v = self.values[i]
            if part is None:
                return v
            off, width = int(part["offset"]), int(part["dwords"])
            if not 0 <= off < off + width <= v.width:
                raise ValueError(f"invalid slice of value {i}")
            self.range_constraints(v.file, v.start + off, width)
            return v._replace(start=v.start + off, width=width)
        return None

    def footprint(self):
        v, a = max(1, self.high["V"]), self.high["A"]
        if a:
            granule = int(self.spec["accum_granule"])
            rounded = f"(* (div (+ {v} {granule - 1}) {granule}) {granule})"
            self.constraints.append(f"(<= (+ {rounded} {a}) {int(self.spec['unified_vgpr_per_simd'])})")
        for file, size in self.high.items():
            key = f"{file.lower()}gpr_allocated"
            if key in self.claim:
                self.constraints.append(f"(= {size} {int(self.claim[key])})")


def _successors(instrs):
    labels = {}
    for pc, ins in enumerate(instrs):
        if label := ins.get("label"):
            if label in labels:
                raise ValueError("duplicate label")
            labels[label] = pc
    graph = []
    for pc, ins in enumerate(instrs):
        m = ins["mnemonic"].strip().lower()
        edges = []
        if m == "s_branch" or m.startswith("s_cbranch_"):
            targets = [op["Label"] for op in ins["srcs"] if "Label" in op]
            if len(targets) != 1 or targets[0] not in labels:
                raise ValueError("invalid branch target")
            edges.append(labels[targets[0]])
        if m not in ("s_branch", "s_endpgm") and pc + 1 < len(instrs):
            edges.append(pc + 1)
        graph.append(edges)
    return graph


@dataclass
class _Effect:
    name: str
    reads: list[_Range]
    writes: list[_Range]
    uses: int = 0
    defs: int = 0
    kills: int = 0
    queues: tuple[str, ...] = ()
    unordered: bool = False
    is_flat: bool = False
    is_non_returning_store: bool = False
    returns_vm: bool = False
    async_result: bool = False


_RMW_PREFIXES = (
    "s_bitset", "s_cmov", "s_addk_", "s_mulk_", "v_fmac_", "v_mac_", "v_pk_fmac_", "v_smfmac_",
    "v_dot", "v_writelane_", "v_cvt_pkaccum_", "v_cvt_pk_fp8_", "v_cvt_pk_bf8_", "v_cvt_sr_fp8_",
    "v_cvt_sr_bf8_", "v_cvt_scalef32_sr_",
)


def _effects(ins, alloc):
    m = ins["mnemonic"].strip().lower()
    if ins.get("wait_directive") is not None:
        raise ValueError("expected lowered waits")
    srcs, dsts = ins["srcs"], ins["dsts"]
    mods = ins.get("mods", ())
    flags = {mod.get("Flag", "").lower() for mod in mods}
    has_glc = bool(flags & {"glc", "sc0"})
    reads = [r for op in srcs if (r := alloc.operand(op))]
    writes = [r for op in dsts if (r := alloc.operand(op))]
    swap = m.startswith(("v_swap_", "v_permlane16_swap_", "v_permlane32_swap_"))
    inout = has_glc and m.startswith(("s_atomic_", "s_buffer_atomic_", "buffer_atomic_"))
    if ((swap and len(dsts) == 1) or (inout and not dsts)) and srcs:
        if r := alloc.operand(srcs[0]):
            writes.append(r)
    if m.startswith(("v_mfma_", "v_smfmac_")) and writes:
        is_mfma = m.startswith("v_mfma_")
        for si, op in enumerate(srcs):
            if (r := alloc.operand(op)) and r.overlaps(writes[0]):
                if is_mfma and si == 2 and r.start == writes[0].start and r.width == writes[0].width:
                    continue
                raise ValueError("matrix result overlaps input")
    if (swap or inout or m.startswith(_RMW_PREFIXES) or "_d16" in m or m.endswith(("_sdwa", "_dpp"))
            or any(mod.get("KeyVal", {}).get("key") in ("row_mask", "bank_mask", "bound_ctrl", "dst_unused")
                   for mod in mods)):
        reads.extend(writes)
    e = _Effect(m, reads, writes)
    for r in reads:
        e.uses |= r.mask
    for r in writes:
        e.defs |= r.mask
        if r.value is None or r.width == alloc.values[r.value].width:
            e.kills |= r.mask
    e.is_flat = m.startswith("flat_")
    if m.startswith(("s_load_", "s_store_", "s_buffer_", "s_atomic_", "s_memtime", "s_memrealtime", "s_sendmsg")):
        e.queues, e.unordered = ("lgkmcnt",), True
    elif m.startswith("ds_") and m != "ds_nop":
        e.queues = ("lgkmcnt",)
    elif e.is_flat:
        e.queues = ("vmcnt", "lgkmcnt")
    elif m.startswith(("buffer_", "tbuffer_", "global_", "scratch_", "image_")):
        e.queues = ("vmcnt",)
    is_store = m.startswith(("buffer_store", "tbuffer_store", "global_store", "scratch_store", "flat_store", "image_store"))
    is_vm_atomic = "_atomic_" in m and "vmcnt" in e.queues
    e.is_non_returning_store = is_store or (is_vm_atomic and not has_glc)
    e.returns_vm = "vmcnt" in e.queues and not e.is_non_returning_store and bool(writes)
    e.async_result = bool(writes) and (
        ("vmcnt" in e.queues and not e.is_non_returning_store)
        or (m.startswith("ds_") and (
            m.startswith(("ds_read", "ds_bpermute_", "ds_permute_", "ds_swizzle_"))
            or "_rtn" in m
            or m in ("ds_append", "ds_consume", "ds_ordered_count")
        ))
        or m.startswith(("s_load_", "s_buffer_load", "s_memtime", "s_memrealtime"))
        or (m.startswith(("s_atomic_", "s_buffer_atomic_")) and has_glc)
    )
    return e


def _exec_and_pending(instrs, effects, graph, caps):
    # None is unreachable. Full and a particular saved pair join to unknown
    # on disagreement. Only a proven full restore permits a whole-vector kill.
    full, unknown = object(), object()
    masks = [None] * len(instrs)
    masks[0] = full
    pending = [{} for _ in instrs]
    work = deque([0])
    while work:
        pc = work.popleft()
        ins, e, saved = instrs[pc], effects[pc], masks[pc]
        after = saved
        name = e.name.removesuffix("_e64").removesuffix("_e32")
        if "_saveexec_" in name:
            after = e.writes[0] if (saved is full and e.writes and e.writes[0].width == 2
                                    and name.endswith("_b64")) else unknown
        elif (name.startswith("v_cmpx_") or "_wrexec_" in name or
              any(op.get("Named", "").lower() in ("exec", "exec_lo", "exec_hi") for op in ins["dsts"])):
            after = unknown
            dst_is_exec = len(ins["dsts"]) == 1 and ins["dsts"][0].get("Named", "").lower() == "exec"
            if (name == "s_mov_b64" and dst_is_exec
                    and (ins["srcs"] == [{"Int": -1}] or isinstance(saved, _Range) and e.reads == [saved])):
                after = full
            elif name in ("s_xor_b64", "s_or_b64") and dst_is_exec and isinstance(saved, _Range):
                has_exec = any(op.get("Named", "").lower() == "exec" for op in ins["srcs"])
                if has_exec and saved in e.reads:
                    after = full if name == "s_or_b64" else saved
        elif isinstance(saved, _Range) and any(saved.overlaps(w) for w in e.writes):
            after = unknown

        out = _step_queue(pc, ins, e, pending[pc], caps)
        for dest in graph[pc]:
            prev = masks[dest]
            merged = after if prev is None or prev == after else unknown
            changed = merged != prev
            masks[dest] = merged
            for key, age in out.items():
                old = pending[dest].get(key)
                if old is None or age < old:
                    pending[dest][key] = age
                    changed = True
            if changed:
                work.append(dest)

    for state, e in zip(masks, effects):
        if state is not full:
            for dst in e.writes:
                if dst.file != "S":
                    e.uses |= dst.mask


def _step_queue(pc, ins, e, pending, caps):
    if e.name == "s_waitcnt":
        waits = {w["counter"].strip().lower(): int(w["value"])
                 for mod in ins.get("mods", []) if (w := mod.get("WaitCnt"))}
        if not waits:
            if ins["srcs"] and "Int" in ins["srcs"][0]:
                imm = int(ins["srcs"][0]["Int"])
                if not 0 <= imm <= 0xFFFF:
                    return dict(pending)
                waits = {"vmcnt": (imm & 15) | ((imm >> 10) & 48), "lgkmcnt": (imm >> 8) & 15}
            else:
                return dict(pending)
        return {key: age for key, age in pending.items()
                if (keep := waits.get(key[0], caps[key[0]])) >= caps[key[0]] or age < keep}
    out = {}
    for key, age in pending.items():
        queue, unordered, old_is_flat, old_returns_vm, dst = key
        if any(dst.overlaps(r) for r in e.reads):
            raise ValueError(f"unwaited {queue} read at instruction {pc}")
        ordered = (
            queue in e.queues
            and not (unordered or e.unordered)
            and not (old_is_flat or e.is_flat)
            and not (e.is_non_returning_store and old_returns_vm)
        )
        for write in e.writes:
            if dst.overlaps(write) and not (
                ordered and e.async_result and dst.value is not None and dst == write
            ):
                raise ValueError(f"unwaited {queue} overwrite at instruction {pc}")
        out[key] = min(age + int(ordered), caps[queue])
    if e.async_result:
        for queue in e.queues:
            for dst in e.writes:
                out[queue, e.unordered, e.is_flat, e.returns_vm, dst] = 0
    return out


def _interference(alloc, effects, graph):
    live = [0] * len(effects)
    exits = live.copy()
    changed = True
    while changed:
        changed = False
        for pc in reversed(range(len(effects))):
            e = effects[pc]
            out = 0
            for dest in graph[pc]:
                out |= live[dest]
            exits[pc] = out
            before = e.uses | (out & ~e.kills)
            if before != live[pc]:
                live[pc] = before
                changed = True
    live[0] |= alloc.entry
    # Add each clique once. Each row only stores neighbors with a larger index.
    rows = [0] * len(alloc.values)
    for file, virtual in alloc.virtual.items():
        if not virtual:
            continue
        physical = alloc.physical[file]
        seen = set()
        for before, after, e in zip(live, exits, effects):
            for clique in (before, after | e.defs):
                group = clique & (virtual | physical)
                if group in seen:
                    continue
                seen.add(group)
                for i in _bits(group & virtual):
                    rows[i] |= group & ~((2 << i) - 1)
            if explicit := (e.uses | e.defs) & physical:
                for i in _bits((before | after | e.defs) & virtual):
                    rows[i] |= explicit
    count = 0
    for i, neighbors in enumerate(rows):
        r = alloc.values[i]
        for j in _bits(neighbors):
            if j < len(rows):
                s = alloc.values[j]
                start, width = s.start, s.width
            else:
                start, width = j - alloc.base[r.file], 1
            alloc.constraints.append(
                f"(or (<= (+ {r.start} {r.width}) {start}) (<= (+ {start} {width}) {r.start}))"
            )
            count += 1
    return count


def cross_check_regalloc_with_z3(
    virtual_prog: Mapping[str, Any], claim: Mapping[str, Any], *, timeout_ms: int = 10000,
) -> dict[str, Any]:
    """Check fixed intervals and the interference graph reconstructed from virtual IR."""
    t0 = time.perf_counter()
    try:
        import z3
    except ImportError:
        return {"status": "UNAVAILABLE", "reason": "z3-solver is not installed", "elapsed_ms": 0.0}

    result = {"status": "FAILED"}
    try:
        instrs = virtual_prog["instrs"]
        if not instrs:
            raise ValueError("empty virtual program")
        alloc = _Allocation(virtual_prog, claim)
        graph = _successors(instrs)
        effects = [_effects(ins, alloc) for ins in instrs]
        _exec_and_pending(instrs, effects, graph, alloc.caps)
        result["pairs_checked"] = _interference(alloc, effects, graph)
        result["values_checked"] = len(alloc.values)
        alloc.footprint()
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        # All variable bindings are fixed. Parse one ground conjunction instead
        # of making several Python-to-Z3 calls for every edge.
        solver.from_string("(assert (and " + " ".join(alloc.constraints or ["true"]) + "))")
        status = solver.check()
        if status == z3.sat:
            result["status"] = "CHECKED"
        elif status == z3.unsat:
            result["reason"] = "assignment violates range, alignment, pinning, footprint or interference"
        else:
            reason = solver.reason_unknown()
            result["status"] = "TIMEOUT" if any(s in reason.lower() for s in ("timeout", "canceled")) else "UNKNOWN"
            result["reason"] = reason
    except (KeyError, ValueError, IndexError, TypeError, z3.Z3Exception) as exc:
        result["reason"] = str(exc)
    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return result
