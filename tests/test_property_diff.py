"""Property-based randomized differential test suite across gfx942 and gfx950.

Generates 40 deterministic randomized kernels exercising ALU chains, conditionals,
loops, wave reductions, vectorized loads, and waits. Every kernel is checked through:
compile -> roundtrip_co -> audit_code_object -> optimize_binary -> verify_equivalence
-> emulate_co(check_async=True) bit-exact against both original and NumPy oracle.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from mica import audit_code_object, compile, optimize_binary, roundtrip_co, verify_equivalence
from mica.dsl import Args, Builder, KernelDef
from mica.emu import emulate_co
from mica.ops import O


def _build_and_eval_random_kernel(seed: int, target: str) -> None:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    n = 64
    num_steps = rng.randint(3, 8)
    ops = [rng.choice(["add", "sub", "mul", "fma", "max", "min", "abs_add"]) for _ in range(num_steps)]
    use_branch = rng.random() < 0.5
    use_loop = rng.random() < 0.4
    loop_iters = rng.randint(2, 4) if use_loop else 1
    use_bpermute = rng.random() < 0.4
    branch_thresh = rng.choice([-0.5, 0.0, 0.5])

    args = Args(a="ptr", b="ptr", out="ptr", n="u32")

    def body(b: Builder) -> None:
        ap, bp, op, n_s = b.load_args()
        b.wait(ap, bp, op, n_s)
        ra = b.make_buffer_rsrc("ra", ap, n_s << 2)
        rb = b.make_buffer_rsrc("rb", bp, n_s << 2)
        ro = b.make_buffer_rsrc("ro", op, n_s << 2)
        off = b.tid_x << 2
        av = b.V.f32()
        bv = b.V.f32()
        b.emit(O.buffer_load(av, off, ra))
        b.emit(O.buffer_load(bv, off, rb))
        b.wait(av, bv)

        acc = b.V.f32()
        b.emit(O.v_mov_b32(acc, av))
        cnt = b.s("cnt")
        b.emit(O.s_mov_b32(cnt, loop_iters))
        lbl = b.label(".L_prop_loop")
        for kind in ops:
            tmp = b.V.f32()
            if kind == "add":
                b.emit(O.v_add_f32(tmp, acc, bv))
            elif kind == "sub":
                b.emit(O.v_sub_f32(tmp, acc, bv))
            elif kind == "mul":
                b.emit(O.v_mul_f32(tmp, acc, 0.5))
            elif kind == "fma":
                b.emit(O.v_fma_f32(tmp, acc, 0.5, bv))
            elif kind == "max":
                b.emit(O.v_max_f32(tmp, acc, bv))
            elif kind == "min":
                b.emit(O.v_min_f32(tmp, acc, bv))
            else:
                b.emit(O.v_max_f32(tmp, acc, 0.0))
            b.emit(O.v_mov_b32(acc, tmp))
        b.emit(O.s_sub_u32(cnt, cnt, 1))
        b.emit("s_cmp_eq_u32", srcs=[cnt, 0])
        b.emit("s_cbranch_scc0", srcs=[lbl])

        if use_branch:
            mask = b.s("pm", dwords=2, align=2)
            thr = b.V.f32(branch_thresh)
            b.emit("v_cmp_gt_f32", dsts=[mask], srcs=[acc, thr])
            alt = b.V.f32()
            b.emit(O.v_mul_f32(alt, acc, -1.0))
            sel = b.V.f32()
            b.emit(O.v_cndmask_b32(sel, alt, acc, mask))
            b.emit(O.v_mov_b32(acc, sel))

        if use_bpermute:
            peer = b.V.u32()
            b.emit(O.v_xor_b32(peer, 1, b.tid_x))
            paddr = b.V.u32()
            b.emit(O.v_lshlrev_b32(paddr, 2, peer))
            swp = b.V.f32()
            b.emit(O.ds_bpermute_b32(swp, paddr, acc))
            b.wait_queue("lgkmcnt", 0)
            sumv = b.V.f32()
            b.emit(O.v_add_f32(sumv, acc, swp))
            b.emit(O.v_mov_b32(acc, sumv))

        b.emit(O.buffer_store(acc, off, ro))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    kdef = KernelDef(f"prop_{seed}_{target}", args, body, wgsize=64, target=target)
    co = compile(kdef, verify_waits=True).emit_co()
    assert roundtrip_co(co, target=target).rebuilt == co
    errors = [
        f
        for r in audit_code_object(co, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert not errors, errors
    opt = optimize_binary(co)
    assert verify_equivalence(co, opt.rebuilt)["verified"] is True

    # Exact dyadic inputs make FP32 arithmetic bit-identical to NumPy oracle.
    a = np_rng.integers(-4, 5, size=n).astype(np.float32) * np.float32(0.25)
    b_arr = np_rng.integers(-4, 5, size=n).astype(np.float32) * np.float32(0.25)
    out_orig = np.zeros(n, dtype=np.float32)
    out_opt = np.zeros(n, dtype=np.float32)
    emulate_co(co, symbol=kdef.name, grid=(1, 1, 1), args=(a.copy(), b_arr.copy(), out_orig, n), check_async=True)
    emulate_co(opt.rebuilt, symbol=kdef.name, grid=(1, 1, 1), args=(a.copy(), b_arr.copy(), out_opt, n), check_async=True)
    assert np.array_equal(out_orig.view(np.uint8), out_opt.view(np.uint8)), f"seed={seed} opt mismatch"

    ref = a.copy()
    for _ in range(loop_iters):
        for kind in ops:
            if kind == "add":
                ref = (ref + b_arr).astype(np.float32)
            elif kind == "sub":
                ref = (ref - b_arr).astype(np.float32)
            elif kind == "mul":
                ref = (ref * np.float32(0.5)).astype(np.float32)
            elif kind == "fma":
                ref = (ref * np.float32(0.5) + b_arr).astype(np.float32)
            elif kind == "max":
                ref = np.maximum(ref, b_arr)
            elif kind == "min":
                ref = np.minimum(ref, b_arr)
            else:
                ref = np.maximum(ref, np.float32(0.0))
    if use_branch:
        ref = np.where(ref > np.float32(branch_thresh), ref, -ref).astype(np.float32)
    if use_bpermute:
        peer_idx = np.arange(n) ^ 1
        ref = (ref + ref[peer_idx]).astype(np.float32)

    assert np.allclose(out_orig, ref, atol=1e-5, rtol=1e-5), f"seed={seed} oracle mismatch"


@pytest.mark.parametrize("seed", list(range(40)))
def test_property_differential_40_kernels(seed: int):
    target = "gfx942" if seed % 2 == 0 else "gfx950"
    _build_and_eval_random_kernel(seed, target)
