"""Seeded translation-validation tests: IR -> regalloc -> verify -> schedule -> optimize_waits -> emu."""

from __future__ import annotations

import random

import numpy as np
import pytest

from mica import Args, Builder, KernelDef, audit_code_object, compile, optimize_waits, roundtrip_co
from mica.emu import bf16_bits, emulate_co
from mica.verify_regalloc import validate_compiled_regalloc


def _build_random_vmem_kernel(seed: int, target: str) -> tuple[KernelDef, tuple[int, int, int], tuple, np.ndarray]:
    rng = random.Random(seed)
    n_loads = rng.randint(2, 5)
    n_ops = rng.randint(3, 8)
    use_loop = rng.choice([False, True])
    iters = rng.randint(1, 3) if use_loop else 1
    arg_names = [f"in{i}" for i in range(n_loads)] + ["out", "n"]
    args = Args(**{name: "ptr" for name in arg_names[:-1]}, n="u32")

    # Pre-plan DAG on indices so Python reference mirrors the emitted IR exactly.
    dag: list[tuple[str, int, int]] = []
    pool_size = n_loads
    for _ in range(n_ops):
        op = rng.choice(["v_add_f32", "v_sub_f32", "v_mul_f32", "v_max_f32"])
        lhs = rng.randrange(pool_size)
        rhs = rng.randrange(pool_size)
        dag.append((op, lhs, rhs))
        pool_size += 1
    out_slot = pool_size - 1

    def body(b: Builder) -> None:
        ptrs = [b.load_arg(f"in{i}") for i in range(n_loads)]
        out_ptr = b.load_arg("out")
        n = b.load_arg("n")
        b.wait(*ptrs, out_ptr, n)
        nbytes = b.s("nbytes")
        b.emit("s_lshl_b32", dsts=[nbytes], srcs=[n, 2])
        rsrcs = [b.make_buffer_rsrc(f"r{i}", p, nbytes) for i, p in enumerate(ptrs)]
        rout = b.make_buffer_rsrc("rout", out_ptr, nbytes)
        base, tid = b.s("base"), b.v("tid")
        b.emit("s_lshl_b32", dsts=[base], srcs=[b.wgid_x, 6])
        b.emit("v_add_u32", dsts=[tid], srcs=[base, b.tid_x])
        b.emit("v_lshlrev_b32", dsts=[tid], srcs=[2, tid])
        acc = b.v("acc")
        b.emit("v_mov_b32", dsts=[acc], srcs=[0])
        cnt = b.s("cnt")
        b.emit("s_mov_b32", dsts=[cnt], srcs=[iters])
        loop_lbl = b.label(".Lloop") if use_loop else None
        vals = [b.v(f"ld{i}") for i in range(n_loads)]
        for v, r in zip(vals, rsrcs):
            b.buffer_load(v, tid, r)
        b.wait(*vals)
        for j, (op, lhs, rhs) in enumerate(dag):
            dst = b.v(f"t{j}")
            b.emit(op, dsts=[dst], srcs=[vals[lhs], vals[rhs]])
            vals.append(dst)
        b.emit("v_add_f32", dsts=[acc], srcs=[acc, vals[out_slot]])
        if use_loop:
            b.emit("s_sub_u32", dsts=[cnt], srcs=[cnt, 1])
            b.emit("s_cmp_gt_u32", srcs=[cnt, 0])
            b.emit("s_cbranch_scc1", srcs=[loop_lbl])
        b.buffer_store(acc, tid, rout)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    np_rng = np.random.default_rng(seed)
    n_elems = 131
    inputs = [np_rng.integers(-4, 5, n_elems).astype(np.float32) / 2 for _ in range(n_loads)]
    work = list(inputs)
    for op, lhs, rhs in dag:
        if op == "v_add_f32":
            work.append(work[lhs] + work[rhs])
        elif op == "v_sub_f32":
            work.append(work[lhs] - work[rhs])
        elif op == "v_mul_f32":
            work.append(work[lhs] * work[rhs])
        else:
            work.append(np.maximum(work[lhs], work[rhs]))
    expected = np.zeros(n_elems, dtype=np.float32)
    for _ in range(iters):
        expected = expected + work[out_slot]
    grid = ((n_elems + 63) // 64, 1, 1)
    kdef = KernelDef(f"tv_vmem_{seed}", args, body, wgsize=64, target=target)
    return kdef, grid, (*inputs, n_elems), expected


def _build_random_lds_mfma_kernel(seed: int, target: str) -> tuple[KernelDef, tuple]:
    rng = random.Random(seed)
    use_swap = rng.choice([False, True])
    args = Args(a="ptr", b="ptr", out="ptr", nbytes="u32")

    def body(b: Builder) -> None:
        pa, pb, po, nb = (b.load_arg(k) for k in ("a", "b", "out", "nbytes"))
        b.wait(pa, pb, po, nb)
        ra = b.make_buffer_rsrc("ra", pa, nb)
        rb = b.make_buffer_rsrc("rb", pb, nb)
        ro = b.make_buffer_rsrc("ro", po, nb)
        tile_a = b.alloc_lds("tile_a", 256)
        tile_b = b.alloc_lds("tile_b", 256)
        voff = b.v("voff")
        b.emit("v_lshlrev_b32", dsts=[voff], srcs=[2, b.tid_x])
        m0_a = b.s("m0_a")
        m0_b = b.s("m0_b")
        b.emit("s_mov_b32", dsts=[m0_a], srcs=[tile_a.offset])
        b.emit("s_mov_b32", dsts=[m0_b], srcs=[tile_b.offset])
        b.set_m0(m0_a)
        b.buffer_load_lds(voff, ra, tile_a, dwords=1)
        b.set_m0(m0_b)
        b.buffer_load_lds(voff, rb, tile_b, dwords=1)
        b.wait_lds(tile_a)
        b.wait_lds(tile_b)
        b.barrier()
        va = b.v("va", dwords=2, align=2)
        vb = b.v("vb", dwords=2, align=2)
        # Every lane reads the same 8-byte pair so all fragments are deterministic and aligned.
        zero = b.v("zero")
        b.emit("v_mov_b32", dsts=[zero], srcs=[0])
        b.ds_read(va, zero, tile_a, bytes_width=8)
        b.ds_read(vb, zero, tile_b, bytes_width=8)
        b.wait(va, vb)
        acc = b.a("acc", dwords=4, align=4)
        left, right = (vb, va) if use_swap else (va, vb)
        b.mfma("v_mfma_f32_16x16x16_bf16", acc, left, right, 0)
        res = b.v("res")
        b.emit("v_accvgpr_read_b32", dsts=[res], srcs=[acc.slice(0, 1)])
        b.buffer_store(res, voff, ro)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    np_rng = np.random.default_rng(seed)
    a = bf16_bits(np_rng.integers(-4, 5, 128).astype(np.float32) / 2)
    b = bf16_bits(np_rng.integers(-4, 5, 128).astype(np.float32) / 2)
    return KernelDef(f"tv_lds_{seed}", args, body, wgsize=64, target=target), (a, b, 256)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_random_ir_translation_validation(target: str) -> None:
    base_seed = 400 if target == "gfx942" else 500
    for i in range(16):
        kdef, grid, (inputs_and_n), expected = _build_random_vmem_kernel(base_seed + i, target)
        *inputs, n_elems = inputs_and_n
        outputs = []
        for sched in (False, True):
            compiled = compile(kdef, schedule=sched)
            assert validate_compiled_regalloc(compiled)["status"] == "CHECKED"
            co = compiled.emit_co()
            assert roundtrip_co(co).rebuilt == co
            assert not [
                f for r in audit_code_object(co, target_hint=target) for f in r["findings"] if f["severity"] == "Error"
            ]
            out = np.full(n_elems, np.nan, dtype=np.float32)
            emulate_co(co, symbol=kdef.name, grid=grid, args=(*(x.copy() for x in inputs), out, n_elems))
            outputs.append(out)
            if not sched:
                opt = optimize_waits(co)
                assert roundtrip_co(opt.rebuilt).rebuilt == opt.rebuilt
                assert not [
                    f
                    for r in audit_code_object(opt.rebuilt, target_hint=target)
                    for f in r["findings"]
                    if f["severity"] == "Error"
                ]
                out_opt = np.full(n_elems, np.nan, dtype=np.float32)
                emulate_co(
                    opt.rebuilt,
                    symbol=kdef.name,
                    grid=grid,
                    args=(*(x.copy() for x in inputs), out_opt, n_elems),
                )
                outputs.append(out_opt)

        np.testing.assert_array_equal(outputs[0], expected)
        for other in outputs[1:]:
            assert np.array_equal(outputs[0].view(np.uint32), other.view(np.uint32))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_random_lds_mfma_translation_validation(target: str) -> None:
    base_seed = 700 if target == "gfx942" else 800
    for i in range(6):
        kdef, (a, b, nbytes) = _build_random_lds_mfma_kernel(base_seed + i, target)
        outputs = []
        for sched in (False, True):
            compiled = compile(kdef, schedule=sched)
            assert validate_compiled_regalloc(compiled)["status"] == "CHECKED"
            co = compiled.emit_co()
            assert roundtrip_co(co).rebuilt == co
            assert not [
                f for r in audit_code_object(co, target_hint=target) for f in r["findings"] if f["severity"] == "Error"
            ]
            out = np.full(64, np.nan, dtype=np.float32)
            emulate_co(co, symbol=kdef.name, grid=(1, 1, 1), args=(a.copy(), b.copy(), out, nbytes))
            outputs.append(out)
            if not sched:
                opt = optimize_waits(co)
                assert roundtrip_co(opt.rebuilt).rebuilt == opt.rebuilt
                assert not [
                    f
                    for r in audit_code_object(opt.rebuilt, target_hint=target)
                    for f in r["findings"]
                    if f["severity"] == "Error"
                ]
                out_opt = np.full(64, np.nan, dtype=np.float32)
                emulate_co(
                    opt.rebuilt, symbol=kdef.name, grid=(1, 1, 1), args=(a.copy(), b.copy(), out_opt, nbytes)
                )
                outputs.append(out_opt)

        for other in outputs[1:]:
            assert np.array_equal(outputs[0].view(np.uint32), other.view(np.uint32))
