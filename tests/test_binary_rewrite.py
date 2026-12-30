"""Tests for binary wait rewriting (`optimize_waits` and `compact_waits`)."""

from __future__ import annotations

import numpy as np
import pytest

from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma, gemm_v2_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.vadd import build_vadd, vadd_grid
from mica import audit_code_object, compact_waits, compile, optimize_waits, reencode_text, roundtrip_co
from mica.emu import bf16_bits, emulate_co


def _splice_text(template_co: bytes, body: str, target: str) -> bytes:
    """Replace template .text with assembled `body` padded with `s_code_end`."""
    rt = roundtrip_co(template_co)
    code = reencode_text(f"// {target}\n.text\n{body}\n")
    assert len(code) <= len(rt.text), f"body ({len(code)}) exceeds template .text ({len(rt.text)})"
    padded = code + b"\x00\x00\x9f\xbf" * ((len(rt.text) - len(code)) // 4)
    return template_co[: rt.offset] + padded + template_co[rt.offset + len(rt.text) :]


def _template(target: str) -> bytes:
    return compile(build_gemm_v2_lds_mfma(target=target)).emit_co()


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("read,write", [
    ("ds_read_b32 v1, v0", "buffer_load_dword v2, s[4:7], 0 offen lds"),
    ("s_buffer_load_dwordx4 s[8:11], s[4:7], 0x0", "buffer_store_dword v1, v0, s[4:7], 0 offen"),
])
def test_wait_preserves_read_before_possible_aliasing_write(target, read, write):
    body = f"{read}\ns_waitcnt lgkmcnt(0)\n{write}\ns_waitcnt vmcnt(0)\ns_barrier\ns_endpgm"
    image = _splice_text(_template(target), body, target)
    asm = roundtrip_co(optimize_waits(image).rebuilt).assembly
    assert asm.index(read) < asm.index("lgkmcnt(0)") < asm.index(write)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_partial_wait_after_branch_preserves_possible_lds_alias(target):
    # Only the fallthrough path issues a second read before the partial wait.
    body = """ds_read_b32 v1, v0
        s_cbranch_scc1 .L14
        ds_read_b32 v3, v0
.L14:
        s_waitcnt lgkmcnt(1)
        buffer_load_dword v2, s[4:7], 0 offen lds
        s_waitcnt vmcnt(0) lgkmcnt(0)
        s_barrier
        s_endpgm"""
    image = _splice_text(_template(target), body, target)
    asm = roundtrip_co(optimize_waits(image).rebuilt).assembly
    assert asm.index("lgkmcnt(1)") < asm.index("buffer_load_dword")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("store,counter", [
    ("buffer_store_dword v1, v0, s[4:7], 0 offen", "vmcnt"),
    ("ds_write_b32 v0, v1", "lgkmcnt"),
])
def test_wait_counts_repeated_loop_issues(target, store, counter):
    body = f"""s_mov_b32 s8, 3
.L4:
        {store}
        s_sub_u32 s8, s8, 1
        s_cmp_lg_u32 s8, 0
        s_cbranch_scc1 .L4
        s_waitcnt {counter}(1)
        s_branch .L20
.L20:
        s_waitcnt {counter}(0)
        s_branch .L28
.L28:
        s_waitcnt {counter}(1)
        s_endpgm"""
    image = _splice_text(_template(target), body, target)
    asm = roundtrip_co(optimize_waits(image).rebuilt).assembly
    assert asm.count(f"{counter}(1)") == 1
    assert asm.index(f"{counter}(1)") < asm.index("s_branch") < asm.index(f"{counter}(0)")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_rejects_unwaited_ds_write_before_barrier(target):
    body = """ds_write_b32 v0, v1
        s_waitcnt lgkmcnt(1)
        s_barrier
        s_endpgm"""
    image = _splice_text(_template(target), body, target)
    with pytest.raises(ValueError, match="DS write.*lgkmcnt\\(0\\)"):
        optimize_waits(image)
    errors = [
        f
        for r in audit_code_object(image, target_hint=target)
        for f in r["findings"]
        if f["severity"] == "Error"
    ]
    assert any("DS write" in f["message"] for f in errors), errors


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_sinks_wait_past_independent_alu_and_cross_queue_op(target: str) -> None:
    tpl = _template(target)
    body = """\
        buffer_load_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        v_add_f32 v3, v2, v2
        ds_read_b32 v4, v0
        v_add_f32 v5, v1, v3
        s_waitcnt lgkmcnt(0)
        v_add_f32 v6, v4, v5
        s_endpgm
    """
    img = _splice_text(tpl, body, target)
    opt = optimize_waits(img)
    assert len(opt.rebuilt) == len(img)
    assert opt.instructions_sunk >= 2
    asm = roundtrip_co(opt.rebuilt).assembly
    lines = [l.split("//")[0].strip() for l in asm.splitlines() if l.strip()]
    vm_idx = next(i for i, l in enumerate(lines) if "vmcnt(0)" in l)
    ds_idx = next(i for i, l in enumerate(lines) if l.startswith("ds_read_b32"))
    use_idx = next(i for i, l in enumerate(lines) if l.startswith("v_add_f32 v5"))
    assert ds_idx < vm_idx < use_idx
    assert not [f for r in audit_code_object(opt.rebuilt) for f in r["findings"] if f["severity"] == "Error"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_stops_sinking_at_raw_waw_dma_store_and_barrier(target: str) -> None:
    tpl = _template(target)

    waw_img = _splice_text(
        tpl,
        """\
        buffer_load_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        v_mov_b32 v1, v2
        s_endpgm
        """,
        target,
    )
    assert optimize_waits(waw_img).instructions_sunk == 0

    dma_img = _splice_text(
        tpl,
        """\
        buffer_load_dword v0, s[4:7], 0 offen lds
        s_waitcnt vmcnt(0)
        v_add_f32 v2, v2, v2
        ds_read_b32 v3, v1
        s_waitcnt lgkmcnt(0)
        v_add_f32 v4, v3, v2
        s_endpgm
        """,
        target,
    )
    dma_opt = optimize_waits(dma_img)
    dma_lines = [l.split("//")[0].strip() for l in roundtrip_co(dma_opt.rebuilt).assembly.splitlines()]
    assert dma_lines.index("s_waitcnt vmcnt(0)") < next(
        i for i, l in enumerate(dma_lines) if l.startswith("ds_read_b32")
    )

    store_img = _splice_text(
        tpl,
        """\
        buffer_store_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        v_add_f32 v3, v2, v2
        buffer_load_dword v4, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        v_add_f32 v5, v4, v3
        s_endpgm
        """,
        target,
    )
    st_opt = optimize_waits(store_img)
    st_lines = [l.split("//")[0].strip() for l in roundtrip_co(st_opt.rebuilt).assembly.splitlines()]
    first_vm = next(i for i, l in enumerate(st_lines) if "vmcnt(0)" in l)
    load_idx = next(i for i, l in enumerate(st_lines) if l.startswith("buffer_load_dword v4"))
    assert first_vm < load_idx

    bar_img = _splice_text(
        tpl,
        """\
        buffer_load_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        s_barrier
        v_add_f32 v3, v1, v2
        s_endpgm
        """,
        target,
    )
    bar_opt = optimize_waits(bar_img)
    bar_lines = [l.split("//")[0].strip() for l in roundtrip_co(bar_opt.rebuilt).assembly.splitlines()]
    assert bar_lines.index("s_waitcnt vmcnt(0)") < bar_lines.index("s_barrier")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_backtracks_when_move_or_delete_would_create_hazard(target: str) -> None:
    tpl = _template(target)
    cases = [
        # SALU_WRITE_M0_TO_LDS_DMA: s_waitcnt lgkmcnt(0) acts as the 1-state spacer.
        """\
        s_load_dword s1, s[0:1], 0x0
        s_mov_b32 m0, s4
        s_waitcnt lgkmcnt(0)
        buffer_load_dword v0, s[8:11], 0 offen lds
        s_waitcnt vmcnt(0)
        v_add_f32 v2, v1, v1
        s_endpgm
        """,
        # VALU_WRITE_VGPR_TO_DPP: 2-state spacer must not collapse.
        """\
        v_mov_b32 v1, v0
        s_waitcnt vmcnt(0)
        s_nop 0
        v_mov_b32_dpp v2, v1 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf
        s_endpgm
        """,
        # VALU_WRITE_VGPR_TO_MFMA: 2-state spacer must not collapse.
        """\
        v_mov_b32 v1, v0
        s_waitcnt vmcnt(0)
        s_nop 0
        v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0
        s_endpgm
        """,
        # MFMA_RAW_TO_VALU: wait cannot be removed if it contributes to MFMA wait states.
        """\
        s_nop 15
        v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0
        s_nop 5
        s_waitcnt vmcnt(0)
        s_nop 0
        v_accvgpr_read v2, a0
        s_endpgm
        """,
    ]
    for body in cases:
        img = _splice_text(tpl, body, target)
        opt = optimize_waits(img)
        errors = [
            f for r in audit_code_object(opt.rebuilt) for f in r["findings"] if f["severity"] == "Error"
        ]
        assert not errors, errors


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_eliminates_redundant_waits_merges_adjacent_and_preserves_fences(target: str) -> None:
    tpl = _template(target)
    img = _splice_text(
        tpl,
        """\
        s_waitcnt vmcnt(0)
        buffer_load_dword v1, v0, s[4:7], 0 offen
        buffer_load_dword v2, v0, s[8:11], 0 offen
        s_waitcnt vmcnt(1)
        s_waitcnt vmcnt(0)
        v_add_f32 v3, v1, v2
        s_waitcnt 0xcf7f
        s_waitcnt expcnt(0)
        s_endpgm
        """,
        target,
    )
    opt = optimize_waits(img)
    asm = roundtrip_co(opt.rebuilt).assembly
    assert opt.waits_eliminated == 1
    assert opt.waits_merged == 1
    assert "s_waitcnt 0xcf7f" in asm
    assert "s_waitcnt expcnt(0)" in asm
    assert asm.count("vmcnt(0)") == 1


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("name", ["vadd", "gemm_v1", "decode_gemv", "gemm_v2", "gemm_v3"])
def test_optimize_waits_all_mica_kernels_bitwise_equivalent(target: str, name: str) -> None:
    rng = np.random.default_rng(19)
    if name == "vadd":
        n = 257
        x = rng.integers(-8, 9, n).astype(np.float32) / 4
        y = rng.integers(-8, 9, n).astype(np.float32) / 4
        kdef, grid, inputs, scalars, shape = build_vadd(target=target), vadd_grid(n), (x, y), (n,), (n,)
    elif name == "gemm_v1":
        m, n, k = 5, 259, 9
        a = rng.integers(-4, 5, (m, k)).astype(np.float32) / 2
        b = rng.integers(-4, 5, (k, n)).astype(np.float32) / 2
        kdef, grid, inputs, scalars, shape = (
            build_gemm_v1_naive(target=target),
            gemm_grid(m, n, k),
            (a, b),
            (m, n, k, 4 * k, 4 * n),
            (m, n),
        )
    elif name == "decode_gemv":
        m, n, k = 2, 3, 259
        x = rng.integers(-4, 5, (m, k)).astype(np.float32)
        w = rng.integers(-4, 5, (n, k)).astype(np.float32)
        kdef, grid, inputs, scalars, shape = (
            build_decode_gemv(target=target, eager_wait=True),
            decode_grid(m, n, k),
            (x, w),
            (n, 4 * k),
            (m, n),
        )
    elif name == "gemm_v2":
        m, n, k = 128, 128, 128
        a = rng.integers(-4, 5, (m, k)).astype(np.float32) / 4
        b = rng.integers(-4, 5, (n, k)).astype(np.float32) / 4
        kdef, grid, inputs, scalars, shape = (
            build_gemm_v2_lds_mfma(target=target),
            gemm_v2_grid(m, n, k),
            (bf16_bits(a), bf16_bits(b)),
            (m, n, k // 32, 2 * k),
            (m, n),
        )
    else:
        m, n, k = 128, 128, 128
        a = rng.integers(-4, 5, (m, k)).astype(np.float32) / 4
        b = rng.integers(-4, 5, (n, k)).astype(np.float32) / 4
        kdef, grid, inputs, scalars, shape = (
            build_gemm_v3_swizzle_db(target=target),
            gemm_v3_grid(m, n, k),
            (bf16_bits(a), bf16_bits(b)),
            (m, n, k // 128, 2 * k),
            (m, n),
        )

    orig = compile(kdef).emit_co()
    opt = optimize_waits(orig)
    assert len(opt.rebuilt) == len(orig)
    rt = roundtrip_co(opt.rebuilt)
    assert rt.rebuilt == opt.rebuilt
    errors = [
        f for r in audit_code_object(opt.rebuilt, target_hint=target) for f in r["findings"] if f["severity"] == "Error"
    ]
    assert not errors, errors

    out_a = np.full(shape, np.nan, dtype=np.float32)
    out_b = np.full(shape, np.nan, dtype=np.float32)
    emulate_co(orig, symbol=kdef.name, grid=grid, args=(*(v.copy() for v in inputs), out_a, *scalars))
    emulate_co(opt.rebuilt, symbol=kdef.name, grid=grid, args=(*(v.copy() for v in inputs), out_b, *scalars))
    assert np.array_equal(out_a.view(np.uint32), out_b.view(np.uint32))

    # compact_waits must also preserve size and roundtrip cleanly.
    compacted = compact_waits(orig)
    assert len(compacted) == len(orig)
    assert roundtrip_co(compacted).rebuilt == compacted


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_binary_schedule_and_replay(target, tmp_path, capsys):
    from mica.audit import main

    body = """s_nop 0
        v_add_f32 v3, v2, v2
        buffer_load_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        s_branch .L18
.L18:
        v_mov_b32 v6, v2
        v_add_f32 v5, v1, v3
        s_endpgm"""
    original = tmp_path / "original.co"
    result = tmp_path / "scheduled.co"
    original.write_bytes(_splice_text(_template(target), body, target))
    command = ["optimize", str(original), "-o", str(result), "--json"]
    assert main(command) == 0
    import json
    report = json.loads(capsys.readouterr().out)
    from mica import verify_equivalence
    assert report["equivalence"] == verify_equivalence(original.read_bytes(), result.read_bytes())
    assert report["load_slots_hoisted"] == report["branch_waits_moved"] == report["nops_removed"] == 1
    asm = roundtrip_co(result.read_bytes()).assembly
    assert asm.index("buffer_load") < asm.index("v_add") < asm.index("s_branch")
    assert asm.index("v_mov") < asm.index("s_waitcnt") < asm.index("v_add_f32 v5")
    assert main(command) == 2
    verify = ["verify", "--equivalence", str(original), str(result)]
    assert main(verify) == 0
    # Independent equivalence verifier accepts reflexivity (original == original).
    assert main(["verify", "--equivalence", str(original), str(original)]) == 0
    # Rejects mutated register.
    result.write_bytes(_splice_text(_template(target), body.replace("v5,", "v7,"), target))
    assert main(verify) == 2
    # Rejects inverted RAW dependency.
    inverted = """s_nop 0
        v_add_f32 v3, v2, v2
        buffer_load_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        s_branch .L18
.L18:
        v_add_f32 v5, v1, v3
        v_mov_b32 v6, v2
        s_endpgm"""
    result.write_bytes(_splice_text(_template(target), inverted, target))
    assert main(verify) == 0  # v5/v6 are independent; valid manual reorder!
    bad_raw = body.replace(
        "v_add_f32 v3, v2, v2\n        buffer_load_dword v1, v0, s[4:7], 0 offen",
        "v_add_f32 v3, v1, v2\n        buffer_load_dword v1, v0, s[4:7], 0 offen",
    )
    if bad_raw != body:
        result.write_bytes(_splice_text(_template(target), bad_raw, target))
        assert main(verify) == 2
    # Rejects missing wait.
    result.write_bytes(_splice_text(_template(target), body.replace("s_waitcnt vmcnt(0)", "s_nop 0"), target))
    assert main(verify) == 2
    # Rejects mutated ELF metadata.
    raw = bytearray(original.read_bytes())
    raw[-1] ^= 0xFF
    result.write_bytes(bytes(raw))
    assert main(verify) == 2


def test_nop_shrinking_and_alias_sinking_and_benchmark_cli(tmp_path, capsys):
    import json
    from mica import analyze_binary, benchmark_binary, optimize_binary, verify_equivalence
    from mica.audit import main

    body = """s_load_dword s4, s[0:1], 0x0
        s_waitcnt lgkmcnt(0)
        buffer_store_dword v1, v0, s[8:11], 0 offen
        v_add_f32 v3, v2, v2
        v_mul_f32 v4, v2, v2
        buffer_load_dword v5, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        v_mov_b32 v6, v5
        s_nop 5
        v_mov_b32_dpp v7, v6 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf
        s_add_u32 s9, s4, 1
        s_endpgm"""
    img = _splice_text(_template("gfx942"), body, "gfx942")
    opt = optimize_binary(img)
    assert opt.nops_shrunk >= 1
    assert opt.hazard_slots_filled >= 1
    assert opt.nop_wait_states_saved >= 5
    assert opt.no_alias_proven >= 1
    assert "s_nop 0" in roundtrip_co(opt.rebuilt).assembly
    eq = verify_equivalence(img, opt.rebuilt)
    assert eq["verified"] and eq["scope"] == "cfg+dependency-dag+audit"
    info = analyze_binary(opt.rebuilt)
    assert info["metrics"]["pressure"]["estimated_waves_per_simd"] >= 1

    orig_path = tmp_path / "orig.co"
    opt_path = tmp_path / "opt.co"
    orig_path.write_bytes(img)
    opt_path.write_bytes(opt.rebuilt)
    assert main(["benchmark", str(orig_path), str(opt_path), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["verified"] and rep["deltas"]["nop_wait_states"] < 0
    assert rep["hardware"]["status"] == "NOT_RUN"

    # End-to-end benchmark CLI with CPU replay on a compiled MICA kernel.
    g2 = compile(build_gemm_v2_lds_mfma(target="gfx942")).emit_co()
    g2_opt = optimize_binary(g2)
    b = benchmark_binary(g2, g2_opt.rebuilt, case="gemm_v2", seed=7)
    assert b["verified"] and b["cpu_replay"]["exact_bits"] is True


def test_verify_equivalence_cli_with_case_and_gpu_benchmark_path(tmp_path, monkeypatch, capsys):
    import json
    import sys
    import types
    import mica.runtime as runtime
    from mica import benchmark_binary, optimize_binary
    from mica.audit import main
    from tools import mi300x_validation as val

    vadd = compile(build_vadd(target="gfx942")).emit_co()
    vadd_opt = optimize_binary(vadd)
    orig_p = tmp_path / "vadd.co"
    opt_p = tmp_path / "vadd_opt.co"
    orig_p.write_bytes(vadd)
    opt_p.write_bytes(vadd_opt.rebuilt)

    assert main(["verify", "--equivalence", str(orig_p), str(opt_p), "--case", "vadd", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["verified"] and rep["cpu_differential"]["exact_bits"] is True
    assert rep["checks"] == {
        "static_equivalence": "PASS", "cpu_differential": "PASS",
        "reference": "PASS", "hardware": "NOT_RUN",
    }

    import struct
    from tools import run_emu_diff as diff_mod

    spec = diff_mod.make_case("vadd", "gfx942", 7)
    expected_bytes = spec.expected.tobytes()
    ptrs: dict[int, _FakeTensor] = {}
    next_ptr = [0x10000]
    corrupt_after = [False]

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = arr.copy()
            self._ptr = next_ptr[0]
            next_ptr[0] += 0x1000
            ptrs[self._ptr] = self

        def cuda(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

        def data_ptr(self):
            return self._ptr

    class _FakeEvent:
        def __init__(self, enable_timing=True):
            self.enable_timing = enable_timing

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, _other):
            return 4.0

    class _FakeStream:
        cuda_stream = 0

        def synchronize(self):
            pass

    class _FakeMod:
        def __init__(self, image, *_a):
            self.is_cand = image == vadd_opt.rebuilt

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def launch(self, _grid, kernargs, **_kw):
            out_ptr = struct.unpack_from("<Q", kernargs, 16)[0]
            buf = ptrs[out_ptr].arr
            data = bytearray(expected_bytes)
            if self.is_cand and corrupt_after[0]:
                data[0] ^= 0xFF
            buf[: len(data)] = np.frombuffer(data, dtype=np.uint8)

    import numpy as np

    fake_torch = types.SimpleNamespace(
        from_numpy=lambda arr: _FakeTensor(arr),
        cuda=types.SimpleNamespace(
            current_stream=lambda: _FakeStream(),
            Event=_FakeEvent,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(val, "device", lambda: {"name": "Fake MI300X"})
    monkeypatch.setattr(runtime, "HipModule", _FakeMod)

    res = benchmark_binary(vadd, vadd_opt.rebuilt, case="vadd", gpu=True)
    assert res["hardware"]["status"] == "PASS"
    assert res["hardware"]["exact_bits"] is True
    assert res["hardware"]["speedup_x"] == 1.0

    corrupt_after[0] = True
    with pytest.raises(ValueError, match="GPU correctness check failed"):
        benchmark_binary(vadd, vadd_opt.rebuilt, case="vadd", gpu=True)


@pytest.mark.parametrize("alu", ["v_mov_b32 v0, v2", "v_mov_b32 v2, v1", "v_mov_b32 v1, v2"])
def test_load_motion_respects_register_dependencies(alu):
    from mica import optimize_binary

    image = _splice_text(_template("gfx942"), f"""{alu}
        buffer_load_dword v1, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        s_endpgm""", "gfx942")
    assert not optimize_binary(image).load_slots_hoisted


def test_schedule_preserves_required_nop_and_join():
    from mica import optimize_binary

    image = _splice_text(_template("gfx942"), """buffer_load_dword v3, v0, s[4:7], 0 offen
        s_cbranch_scc1 .L14
        s_waitcnt vmcnt(0)
        s_branch .L14
.L14:
        v_mov_b32 v1, v0
        s_nop 1
        v_mov_b32_dpp v2, v1 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf
        s_waitcnt vmcnt(0)
        s_endpgm""", "gfx942")
    opt = optimize_binary(image)
    assert not opt.branch_waits_moved
    assert not opt.nops_removed


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_independent_verifier_rejects_cross_lane_writes(target):
    from mica import verify_equivalence

    # Wave-local addresses are four bytes apart. Offset 4 aliases the next lane.
    prefix = """v_lshrrev_b32 v4, 6, v0
        v_add_u32 v4, v4, v0
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v1, 1
        v_mov_b32 v2, 2
"""
    first = "ds_write_b32 v4, v1\ns_waitcnt lgkmcnt(0)\n"
    second = "ds_write_b32 v4, v2 offset:4\ns_waitcnt lgkmcnt(0)\n"
    tail = "ds_read_b32 v3, v4\ns_waitcnt lgkmcnt(0)\ns_endpgm"
    tpl = _template(target)
    a = _splice_text(tpl, prefix + first + second + tail, target)
    b = _splice_text(tpl, prefix + second + first + tail, target)
    with pytest.raises(ValueError, match="dependency edge"):
        verify_equivalence(a, b)


@pytest.mark.parametrize("read,write", [
    ("ds_read_b32 v1, v0", "buffer_load_dword v2, s[4:7], 0 offen lds"),
    ("s_buffer_load_dwordx4 s[8:11], s[4:7], 0x0", "buffer_store_dword v1, v0, s[4:7], 0 offen"),
])
def test_independent_verifier_rejects_missing_read_drain(read, write):
    from mica import verify_equivalence

    tpl = _template("gfx942")
    tail = f"{write}\ns_waitcnt vmcnt(0) lgkmcnt(0)\ns_barrier\ns_endpgm"
    a = _splice_text(tpl, f"{read}\ns_waitcnt lgkmcnt(0)\n{tail}", "gfx942")
    b = _splice_text(tpl, f"{read}\n{tail}", "gfx942")
    with pytest.raises(ValueError, match="read"):
        verify_equivalence(a, b)


def test_expcnt_fence_cannot_change_position():
    from mica import verify_equivalence

    tpl = _template("gfx942")
    a = _splice_text(tpl, "v_mov_b32 v1, v2\ns_waitcnt expcnt(0)\ns_endpgm", "gfx942")
    b = _splice_text(tpl, "s_waitcnt expcnt(0)\nv_mov_b32 v1, v2\ns_endpgm", "gfx942")
    with pytest.raises(ValueError, match="dependency edge"):
        verify_equivalence(a, b)


def test_benchmark_rejects_identically_unwritten_results():
    from mica import benchmark_binary

    tpl = compile(build_vadd(target="gfx942")).emit_co()
    empty = _splice_text(tpl, "s_nop 0\ns_endpgm", "gfx942")
    with pytest.raises(ValueError, match="reference"):
        benchmark_binary(empty, empty, case="vadd")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_repair_waits_strengthens_counters_at_fixed_offsets(target):
    from mica import repair_waits

    body = """buffer_load_dword v0, s[4:7], 0 offen lds
        ds_write_b32 v1, v2
        s_waitcnt vmcnt(17) lgkmcnt(2)
        s_barrier
        ds_read_b32 v5, v6
        s_nop 0
        v_add_u32 v7, v5, v6
        s_endpgm"""
    template = _template(target)
    image = _splice_text(template, body, target)
    with pytest.raises(ValueError, match="baseline wait"):
        optimize_waits(image)
    fixed = repair_waits(image)
    expected = body.replace("vmcnt(17) lgkmcnt(2)", "vmcnt(0) lgkmcnt(0)")
    expected = expected.replace("s_nop 0", "s_waitcnt lgkmcnt(0)")
    assert fixed == _splice_text(template, expected, target)
    assert repair_waits(fixed) == fixed


@pytest.mark.parametrize("slot", ["s_nop 1", "s_waitcnt expcnt(0)", "s_nop 2"])
def test_repair_preserves_protected_slots_and_rejects_partial_results(slot):
    from mica import repair_waits

    body = f"""ds_write_b32 v0, v1
        s_nop 0
        s_barrier
        ds_write_b32 v2, v3
        {slot}
        s_barrier
        s_endpgm"""
    with pytest.raises(ValueError, match="insufficient wait slots"):
        repair_waits(_splice_text(_template("gfx942"), body, "gfx942"))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_counter_repair_cannot_cover_m0_issue_hazard(target):
    from mica import repair_waits

    body = """s_add_u32 m0, 0, s8
        buffer_load_dword v0, s[4:7], 0 offen lds
        s_waitcnt vmcnt(1)
        s_barrier
        s_endpgm"""
    with pytest.raises(ValueError, match="SALU_WRITE_M0_TO_LDS_DMA"):
        repair_waits(_splice_text(_template(target), body, target))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_repair_restores_gemm_dma_and_async_replay(target):
    from mica import repair_waits

    kernel = build_gemm_v2_lds_mfma(target=target)
    image = compile(kernel).emit_co()
    rt = roundtrip_co(image)
    lines = rt.assembly.splitlines()
    barrier = next(i for i, line in enumerate(lines) if "s_barrier" in line)
    assert "vmcnt(0)" in lines[barrier - 1]
    lines[barrier - 1] = lines[barrier - 1].replace("vmcnt(0)", "vmcnt(1)")
    damaged = image[:rt.offset] + reencode_text("\n".join(lines)) + image[rt.offset + len(rt.text):]
    with pytest.raises(ValueError, match="LDS DMA"):
        optimize_waits(damaged)
    fixed = repair_waits(damaged)
    assert fixed == image
    m, n, k = 128, 128, 64
    rng = np.random.default_rng(42)
    a = rng.integers(-4, 5, (m, k)).astype(np.float32)
    b = rng.integers(-4, 5, (n, k)).astype(np.float32)
    out = np.full((m, n), np.nan, dtype=np.float32)
    emulate_co(fixed, symbol=kernel.name, grid=gemm_v2_grid(m, n, k), check_async=True,
               args=(bf16_bits(a), bf16_bits(b), out, m, n, k // 32, 2 * k))
    np.testing.assert_array_equal(out, a @ b.T)


_MASKED_ARM = """s_load_dwordx2 s[4:5], s[0:1], 0x0
v_lshlrev_b32 v1, 2, v0
v_mov_b32 v2, 3
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 0, 0
v_mov_b32 v2, 7
s_cbranch_scc1 .L28
v_add_u32 v2, 1, v2
s_branch .L34
.L28:
s_mov_b64 exec, 1
v_mov_b32 v2, 9
s_mov_b64 exec, -1
.L34:
global_store_dword v1, v2, s[4:5]
s_waitcnt vmcnt(0)
s_endpgm"""


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("masked", [True, False])
def test_branch_sink_observes_the_original_exec_lanes(target, masked):
    from mica import optimize_binary, verify_equivalence

    template = compile(build_vadd(target=target, wgsize=64)).emit_co()
    body = _MASKED_ARM if masked else _MASKED_ARM.replace("s_mov_b64 exec, 1\n", "").replace(".L34", ".L30")
    original = _splice_text(template, body, target)
    opt = optimize_binary(original)
    report = verify_equivalence(original, opt.rebuilt)
    assert opt.cross_block_ops_moved == report["cross_block_moves"] == int(not masked)
    for image in (original, opt.rebuilt):
        dst = np.zeros(64, np.uint32)
        emulate_co(image, symbol="vadd_f32", grid=(1, 1, 1),
                   args=(dst, dst, dst, 64), check_async=True)
        assert dst.tolist() == ([9] + [7] * 63 if masked else [9] * 64)

    # Challenge the checker with a hand-written move even when the scheduler refuses it.
    if masked:
        moved = body.replace("v_mov_b32 v2, 7\n", "").replace(
            "v_add_u32 v2", "v_mov_b32 v2, 7\nv_add_u32 v2"
        )
        with pytest.raises(ValueError, match="illegal cross-block"):
            verify_equivalence(original, _splice_text(template, moved, target))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_differential_uses_private_snapshots_of_every_distinct_span(target, monkeypatch):
    from mica import _native, verify_equivalence

    image = compile(build_vadd(target=target)).emit_co()
    a = np.arange(64, dtype=np.float32)
    out = bytearray(a.nbytes)
    spec = dict(symbol="vadd_f32", grid=vadd_grid(a.size),
                args=(a, memoryview(a), memoryview(out), a.size), async_schedules=1)
    original = a.copy()
    report = verify_equivalence(image, image, emulate=spec)
    assert report["checks"] == {
        "static_equivalence": "PASS", "cpu_differential": "PASS",
        "reference": "NOT_RUN", "hardware": "NOT_RUN",
    }
    assert report["cpu_differential"]["buffers_compared"] == 2
    assert not any(out)
    np.testing.assert_array_equal(a, original)
    with pytest.raises(ValueError, match="partially overlapping"):
        verify_equivalence(image, image, emulate={**spec, "args": (a, a[1:], out, a.size)})
    with pytest.raises(ValueError, match="at least one buffer"):
        verify_equivalence(image, image, emulate={**spec, "args": (1,)})

    # Inject a difference after static verification, exclusively in bytearray storage.
    run = _native.emulate_co
    calls = 0

    def perturb(*args):
        nonlocal calls
        meta, updated = run(*args)
        calls += 1
        if calls == 2:
            updated[-1] = bytes([updated[-1][0] ^ 1]) + updated[-1][1:]
        return meta, updated

    monkeypatch.setattr(_native, "emulate_co", perturb)
    with pytest.raises(ValueError, match="differ.*buffer 1"):
        verify_equivalence(image, image, emulate=spec)
    assert not any(out)
    np.testing.assert_array_equal(a, original)


@pytest.mark.parametrize("waits_only", [False, True])
def test_cli_reports_final_bytes_without_rechecking(tmp_path, capsys, monkeypatch, waits_only):
    import json
    from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db
    from mica import _native, verify_equivalence
    from mica.audit import main

    original = compile(build_gemm_v3_swizzle_db()).emit_co()
    src, dst = tmp_path / "in.co", tmp_path / "out.co"
    src.write_bytes(original)
    args = ["optimize", str(src), "-o", str(dst), "--json"]
    if waits_only:
        args.append("--waits-only")
    with monkeypatch.context() as patch:
        patch.setattr(_native, "verify_binary_equivalence", lambda *_: pytest.fail("duplicate check"))
        assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    if not waits_only:
        assert result["hazard_slots_filled"] > 1
    assert result["equivalence"] == verify_equivalence(original, dst.read_bytes())


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_fixed_repair_covers_load_overwritten_without_a_read(target):
    from mica import repair_waits

    body = """buffer_load_dword v2, v0, s[4:7], 0 offen
        s_waitcnt vmcnt(1)
        v_mov_b32 v2, v3
        s_endpgm"""
    template = _template(target)
    damaged = _splice_text(template, body, target)
    fixed = _splice_text(template, body.replace("vmcnt(1)", "vmcnt(0)"), target)
    assert repair_waits(damaged) == fixed
    assert repair_waits(damaged, allow_repack=True) == fixed


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("producer, delay, consumer", [
    ("s_add_u32 m0, 0, s8", "s_nop 0", "buffer_load_dword v0, s[4:7], 0 offen lds"),
    ("s_sub_u32 m0, s8, 0x440", "s_nop 0", "buffer_load_dword v0, s[4:7], 0 offen lds"),
    ("ds_write_b32 v0, v1", "s_waitcnt lgkmcnt(0)", "s_barrier"),
])
def test_repack_preserves_branches_and_ordinary_instruction_bytes(target, producer, delay, consumer):
    from mica import optimize_binary, repair_waits

    wide = "v_add_u32_e64 v3, v3, s8"
    narrow = "v_add_u32 v3, s8, v3"
    body = f"""s_branch .L4
.L4:
        {wide}
        s_nop 2
        {producer}
        {consumer}
        s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
        s_endpgm"""
    expected = body.replace(wide, narrow).replace(consumer, f"{delay}\n{consumer}")
    template = _template(target)
    damaged = _splice_text(template, body, target)
    with pytest.raises(ValueError):
        optimize_binary(damaged)
    with pytest.raises(ValueError):
        repair_waits(damaged)
    fixed = repair_waits(damaged, allow_repack=True)
    assert fixed == _splice_text(template, expected, target)
    assert repair_waits(fixed, allow_repack=True) == fixed


@pytest.mark.parametrize("prefix", [
    "v_add_u32_e64 v3, v3, s8\ns_branch .Lc\n.Lc:",
    "v_add_u32_e64 v3, v3, s8\ns_cbranch_scc0 .Lc\n.Lc:",
    "v_add_u32_e64 v3, v3, s8\nds_write_b32 v0, v1\ns_barrier",
    "v_add_u32 v3, s8, v3",
    "v_sub_u32_e64 v3, v3, s8",
])
def test_repack_refuses_cross_block_partial_and_noncommutative_edits(prefix):
    from mica import repair_waits

    body = f"{prefix}\nds_write_b32 v2, v3\ns_barrier\ns_endpgm"
    damaged = _splice_text(_template("gfx942"), body, "gfx942")
    with pytest.raises(ValueError, match="insufficient local space"):
        repair_waits(damaged, allow_repack=True)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("before, after", [
    ("s_mov_b32 s9, 0x200", "s_movk_i32 s9, 512"),
    ("v_sub_u32_e64 v2, v2, s8", "v_subrev_u32 v2, s8, v2"),
])
def test_repack_can_fund_a_delay_from_a_later_literal_or_subtract(target, before, after):
    from mica import repair_waits

    dma = "buffer_load_dword v0, s[4:7], 0 offen lds"
    body = f"s_mov_b32 m0, s8\n{dma}\n{before}\ns_waitcnt vmcnt(0)\ns_endpgm"
    expected = body.replace(before, after).replace(dma, f"s_nop 0\n{dma}")
    template = _template(target)
    damaged = _splice_text(template, body, target)
    fixed = repair_waits(damaged, allow_repack=True)
    assert fixed == _splice_text(template, expected, target)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("from_after", [False, True])
def test_schedule_m0_delay_and_strengthen_counter_without_padding(target, from_after):
    from mica import repair_waits, verify_equivalence

    independent = "v_mov_b32 v2, 42"
    producer = "s_add_u32 m0, 0, s8"
    dma = "buffer_load_dword v0, s[4:7], 0 offen lds"
    tail = "s_waitcnt vmcnt(1)\ns_barrier\ns_endpgm"
    order = [producer, dma, independent] if from_after else [independent, producer, dma]
    template = _template(target)
    damaged = _splice_text(template, "\n".join([*order, tail]), target)
    with pytest.raises(ValueError, match="pipeline hazard"):
        repair_waits(damaged)
    fixed = repair_waits(damaged, allow_repack=True)
    drained = tail.replace("vmcnt(1)", "vmcnt(0)")
    expected = "\n".join((producer, independent, dma, drained))
    assert fixed == _splice_text(template, expected, target)
    reference = "\n".join([*order, drained]).replace(dma, f"s_nop 0\n{dma}")
    assert verify_equivalence(_splice_text(template, reference, target), fixed)["verified"]


@pytest.mark.parametrize("prefix", [
    "s_mov_b32 s8, s0",
    "s_mov_b32 s9, 0x8000\ns_barrier",
    "v_mov_b32 v2, 42\ns_mov_b64 exec, s[10:11]",
    "v_mov_b32 v2, 42\ns_waitcnt vmcnt(0)",
    "v_mov_b32 v2, 42\ns_branch .L8\n.L8:",
    "v_mov_b32 v2, 42\ns_cbranch_scc1 .L8\n.L8:",
])
def test_schedule_m0_refuses_dependencies_fences_and_overflow(prefix):
    from mica import repair_waits

    body = f"""{prefix}
        s_add_u32 m0, 0, s8
        buffer_load_dword v0, s[4:7], 0 offen lds
        s_waitcnt vmcnt(0)
        s_endpgm"""
    damaged = _splice_text(_template("gfx942"), body, "gfx942")
    with pytest.raises(ValueError, match="insufficient local space"):
        repair_waits(damaged, allow_repack=True)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("donor", ["s_mov_b32 s10, 0x200", "v_sub_u32_e64 v3, v0, s10", "v_mov_b32 v3, 42"])
def test_repacked_dma_and_integer_result_on_four_waves(target, donor):
    from mica import repair_waits

    body = f"""s_load_dwordx2 s[4:5], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x8
        s_mov_b32 s6, -1
        s_mov_b32 s7, 0x20000
        s_mov_b32 s10, 13
        v_lshlrev_b32 v1, 2, v0
        v_readfirstlane_b32 s11, v0
        s_lshl_b32 s11, s11, 2
        s_waitcnt lgkmcnt(0)
        {donor}
        s_mov_b32 m0, s11
        buffer_load_dword v1, s[4:7], 0 offen lds
        s_waitcnt vmcnt(0)
        s_barrier
        ds_read_b32 v2, v1
        s_waitcnt lgkmcnt(0)
        {"v_mov_b32 v3, s10" if donor.startswith("s_") else ""}
        v_add_u32 v2, v2, v3
        global_store_dword v1, v2, s[8:9]
        s_waitcnt vmcnt(0)
        s_endpgm"""
    fixed = repair_waits(_splice_text(_template(target), body, target), allow_repack=True)
    lanes = np.arange(256, dtype=np.uint32)
    src, out = lanes * 3, np.zeros_like(lanes)
    emulate_co(fixed, symbol="gemm_v2_lds_mfma", grid=(1, 1, 1), check_async=True, async_schedules=3,
               args=(src, out, out.copy(), 0, 0, 0, 0))
    delta = 512 if donor.startswith("s_") else lanes - 13 if donor.startswith("v_sub") else 42
    np.testing.assert_array_equal(out, src + delta)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_repack_delays_both_packed_consumers_of_one_mfma(target):
    from mica import repair_waits, verify_equivalence

    work = "v_mov_b32 v12, 42\n" * 12
    producer = "v_mfma_f32_16x16x4_f32 v[4:7], v2, v3, 0"
    body = f"""s_load_dwordx2 s[4:5], s[0:1], 0x0
        v_lshlrev_b32 v1, 4, v0
        v_mov_b32 v2, 1.0
        v_mov_b32 v3, 2.0
        s_nop 3
        s_waitcnt lgkmcnt(0)
        {producer}
        v_pk_fma_f32 v[8:9], v[4:5], v[2:3], v[2:3]
        v_pk_fma_f32 v[10:11], v[6:7], v[2:3], v[2:3]
        {work}
        global_store_dwordx4 v1, v[8:11], s[4:5]
        s_waitcnt vmcnt(0)
        s_endpgm"""
    template = _template(target)
    image = _splice_text(template, body, target)
    with pytest.raises(ValueError, match="pipeline hazard"):
        repair_waits(image)
    fixed = repair_waits(image, allow_repack=True)
    padded = _splice_text(template, body.replace(producer, producer + "\ns_nop 15"), target)
    assert verify_equivalence(padded, fixed)["verified"]
    assert repair_waits(fixed) == fixed
    out = np.zeros((256, 4), dtype=np.float32)
    emulate_co(fixed, symbol="gemm_v2_lds_mfma", grid=(1, 1, 1), check_async=True,
               args=(out, out.copy(), out.copy(), 0, 0, 0, 0))
    np.testing.assert_array_equal(out, np.tile([9, 18, 9, 18], (256, 1)))


@pytest.mark.parametrize("boundary", ["s_barrier", "s_waitcnt vmcnt(0)", "v_mov_b32 v2, 1", "s_mov_b64 exec, s[4:5]"])
def test_repack_cannot_sink_mfma_read_across_fence_or_input_overwrite(boundary):
    from mica import repair_waits

    work = "v_mov_b32 v12, 42\n" * 12
    body = f"""v_mfma_f32_16x16x4_f32 v[4:7], v2, v3, 0
        v_pk_fma_f32 v[8:9], v[4:5], v[2:3], v[2:3]
        {boundary}
        {work}
        s_endpgm"""
    with pytest.raises(ValueError, match="insufficient independent work"):
        repair_waits(_splice_text(_template("gfx942"), body, "gfx942"), allow_repack=True)


def _m0_pair(update, kill):
    return f"""
        s_add_u32 m0, 0, s8
        buffer_load_dword v0, s[4:7], 0 offen lds
        {update}
        buffer_load_dword v1, s[4:7], 0 offen lds
        {kill}
        v_mov_b32 v2, 42
        s_waitcnt vmcnt(0)
        s_barrier
        s_endpgm
    """


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_repack_uses_m0_increment_only_when_scc_is_dead(target):
    from mica import repair_waits

    body = _m0_pair("s_add_u32 m0, 0x100, s8", "s_add_u32 s9, 1, s9")
    image = _splice_text(_template(target), body, target)
    fixed = repair_waits(image, allow_repack=True)
    assert len(fixed) == len(image)
    assert repair_waits(fixed) == fixed
    assert "s_addk_i32 m0," in roundtrip_co(fixed).assembly


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_repack_prefers_independent_work_over_an_extra_m0_nop(target):
    from mica import repair_waits

    body = "v_mov_b32 v3, 7\n" + _m0_pair("s_add_u32 m0, 0x100, s8", "s_add_u32 s9, 1, s9")
    image = _splice_text(_template(target), body, target)
    fixed = repair_waits(image, allow_repack=True)
    asm = roundtrip_co(fixed).assembly
    assert asm.count("s_add_u32 m0,") == 2
    assert "s_nop" not in asm
    assert repair_waits(fixed) == fixed


@pytest.mark.parametrize("update, kill", [
    ("s_add_u32 m0, 0x100, s9", "s_add_u32 s9, 1, s9"),
    ("s_add_u32 m0, 0x8000, s8", "s_add_u32 s9, 1, s9"),
    ("s_add_u32 m0, 0x100, s8", "s_addc_u32 s9, 1, s9"),
    ("s_add_u32 m0, 0x100, s8", "s_cselect_b32 s9, 1, s9"),
])
def test_repack_refuses_unproven_m0_steps(update, kill):
    from mica import repair_waits

    image = _splice_text(_template("gfx942"), _m0_pair(update, kill), "gfx942")
    with pytest.raises(ValueError, match="insufficient local space"):
        repair_waits(image, allow_repack=True)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("join, accepted", [
    ("s_add_u32 s9, 0x900, s8", True),
    ("s_add_u32 s9, 0x800, s8", False),
    ("s_mov_b64 s[8:9], s[10:11]", False),
])
def test_m0_base_delta_must_agree_on_every_incoming_path(target, join, accepted):
    from mica import repair_waits

    # The first add sets SCC. One arm may redefine either scalar base.
    label = ".L14" if join.startswith("s_add") else ".L10"
    body = f"""
        s_add_u32 s9, 0x900, s8
        s_cbranch_scc1 {label}
        {join}
        {label}:
        s_add_u32 m0, 0x200, s9
        v_mfma_f32_16x16x16_bf16 v[32:35], v[8:9], v[10:11], 0
        global_load_lds_dword v[0:1], off
        s_add_u32 m0, 0x280, s8
        global_load_lds_dword v[2:3], off
        s_add_u32 m0, 0x280, s9
        global_load_lds_dword v[4:5], off
        s_add_u32 s10, 1, s10
        s_waitcnt vmcnt(0)
        s_endpgm
    """
    image = _splice_text(_template(target), body, target)
    if not accepted:
        with pytest.raises(ValueError, match="insufficient local space"):
            repair_waits(image, allow_repack=True)
        return
    fixed = repair_waits(image, allow_repack=True)
    assert repair_waits(fixed) == fixed
    assert roundtrip_co(fixed).assembly.count("s_addk_i32 m0,") == 2


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("kill", ["s_add_i32", "s_addc_u32"])
def test_m0_increment_and_signed_subtraction_fund_separate_delays(target, kill):
    from mica import repair_waits

    body = f"""s_add_u32 m0, 0x880, m0
        buffer_load_dword v4, s[12:15], s60 offen lds
        {kill} s60, s43, s60
        s_waitcnt vmcnt(0)
        s_branch .L1c
        .L1c:
        v_mfma_f32_16x16x4_f32 v[4:7], v2, v3, 0
        v_sub_i32 v16, s40, v30
        v_max3_f32 v25, v4, v5, v28
        s_endpgm"""
    image = _splice_text(_template(target), body, target)
    if kill == "s_addc_u32":
        with pytest.raises(ValueError, match="insufficient local space"):
            repair_waits(image, allow_repack=True)
        return
    fixed = repair_waits(image, allow_repack=True)
    asm = roundtrip_co(fixed).assembly
    assert "s_addk_i32 m0, 2176" in asm
    assert "v_sub_u32 v16, s40, v30" in asm
    assert "s_branch .L1c" in asm
    assert repair_waits(fixed) == fixed


_STORE_LOOP = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[8:9], s[0:1], 8
    s_load_dword s10, s[0:1], 16
    s_mov_b32 s6, -1
    s_mov_b32 s7, 0x20000
    s_mov_b32 s11, 0
    v_lshlrev_b32 v1, 2, v0
    v_mov_b32 v4, v0
    v_mov_b32 v5, 22
    v_mov_b32 v6, 33
    v_mov_b32 v7, 44
    s_waitcnt lgkmcnt(0)
    v_add_u32_e64 v3, v0, s11
    s_mov_b32 m0, s11
    buffer_load_dword v1, s[4:7], 0 offen lds
    s_waitcnt vmcnt(0)
    s_barrier
    s_cmp_lt_u32 s10, 2
    s_cbranch_scc0 .Ljoin
    v_lshrrev_b32 v2, 4, v0
.Ljoin:
    s_cmp_lt_u32 s10, 2
    s_cbranch_scc0 .Lgate
    v_lshrrev_b32 v2, 1, v0
    s_branch .Lout
.Lgate:
    s_cmp_eq_u32 s10, 2
    s_cbranch_scc0 .Lloop
    v_lshrrev_b32 v2, 2, v0
    s_branch .Lout
.Lloop:
    v_lshlrev_b32 v2, 4, v0
    ds_write_b128 v2, v[4:7]
    s_barrier
    s_addk_i32 s11, 1
    v_lshlrev_b32 v2, 4, v0
    ds_write_b128 v2, v[4:7] offset:1024
    s_barrier
    s_cmp_lt_i32 s11, 2
    s_cbranch_scc0 .Lread
    s_branch .Lloop
.Lread:
    ds_read_b32 v3, v2 offset:1024
    s_waitcnt lgkmcnt(0)
    v_add_u32 v2, v2, v3
.Lout:
    global_store_dword v1, v2, s[8:9]
    s_waitcnt vmcnt(0)
    s_endpgm
"""


def _store_loop_image(tmp_path, body):
    from tests.test_emu_tier_a import _build_co

    return _build_co(tmp_path, "gfx950", body, name="store_loop", lds_bytes=2048)


def test_repack_drains_store_loop_and_preserves_both_bypasses(tmp_path):
    from mica import optimize_binary, repair_waits

    image = _store_loop_image(tmp_path, _STORE_LOOP)
    fixed = repair_waits(image, allow_repack=True)
    assert repair_waits(fixed) == fixed
    assert roundtrip_co(fixed).assembly.count("v_lshlrev_b32 v2, 4, v0") == 1
    lanes = np.arange(64, dtype="uint32")
    for code in (fixed, optimize_binary(fixed).rebuilt):
        for selector, expected in [(1, lanes >> 1), (2, lanes >> 2), (3, lanes * 17)]:
            out = np.zeros_like(lanes)
            emulate_co(code, symbol="store_loop", grid=(1, 1, 1), args=(lanes, out, selector),
                       check_async=True, async_schedules=2)
            np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("old, new", [
    ("s_cmp_lt_u32 s10, 2", "s_cmp_lt_u32 s10, 1"),
    ("v_lshrrev_b32 v2, 4, v0", "s_cmp_eq_u32 s10, 1"),
    ("v_lshrrev_b32 v2, 1, v0", "v_lshrrev_b32 v2, 1, v2"),
    ("v_lshrrev_b32 v2, 2, v0", "s_mov_b64 exec, 0"),
    ("s_branch .Lloop", "v_mov_b32 v0, 0\n    s_branch .Lloop"),
    ("s_branch .Lloop", "v_mov_b32 v2, 0\n    s_branch .Lloop"),
    ("s_branch .Lloop", "s_mov_b64 exec, 1\n    s_branch .Lloop"),
])
def test_repack_rejects_unproven_store_address_motion(tmp_path, old, new):
    from mica import repair_waits

    image = _store_loop_image(tmp_path, _STORE_LOOP.replace(old, new, 1))
    with pytest.raises(ValueError, match="insufficient wait slots"):
        repair_waits(image, allow_repack=True)


def test_packed_leaf_cannot_fill_dma_delay_with_vccz_producer(tmp_path):
    from mica import repair_waits, verify_equivalence
    from tests.test_emu_tier_a import _build_co

    # The product has no carry on any lane, so the MAD clears a nonzero VCC.
    init = """
    s_load_dwordx2 s[6:7], s[0:1], 0
    s_load_dwordx2 s[4:5], s[0:1], 8
    s_mov_b64 vcc, -1
    v_mov_b32 v14, 0
    v_mov_b32 v15, 0
    v_lshlrev_b32 v1, 2, v0
    v_lshlrev_b32 v6, 4, v0
    s_waitcnt lgkmcnt(0)
    """
    mad = "v_mad_u64_u32 v[2:3], vcc, v0, 0, v[14:15]\n"
    read = "s_mov_b32 m0, src_vccz\n"
    store = """
    s_mov_b32 s9, m0
    v_mov_b32 v8, s9
    global_store_dword v1, v8, s[4:5]
    s_endpgm
    """
    pair = [_build_co(tmp_path, "gfx950", init + order + store)
            for order in (mad + read, read + mad)]
    for co, expected in zip(pair, (1, 0), strict=True):
        out = np.full(64, 2, dtype=np.uint32)
        emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(out.copy(), out, 64))
        np.testing.assert_array_equal(out, expected)
    with pytest.raises(ValueError, match="dependency edge"):
        verify_equivalence(*pair)

    leaf = """
    global_load_lds_dwordx4 v6, s[6:7]
    s_waitcnt vmcnt(0)
    s_getpc_b64 vcc
    s_add_i32 vcc_lo, vcc_lo, 8
    s_branch .Lsquare
    s_branch .Ldone
.Lsquare:
    v_pk_mul_f32 v[2:3], v[2:3], v[2:3]
    s_setpc_b64 vcc
.Ldone:
    """
    damaged = _build_co(tmp_path, "gfx950", init + mad + read + leaf + store, lds_bytes=2048)
    with pytest.raises(ValueError, match="unsafe local swap"):
        repair_waits(damaged, allow_repack=True)


def _packed_leaf_probe(tmp_path, *, tail="s_nop 4", reads=5, value="2.0"):
    from tests.test_emu_tier_a import _build_co

    fillers = "\n".join(f"ds_read_b64 v[{k}:{k+1}], v1" for k in range(6, 6+2*reads, 2))
    return _build_co(tmp_path, "gfx950", f"""
    s_load_dwordx2 s[4:5], s[0:1], 8
    v_lshlrev_b32 v1, 3, v0
    v_mov_b32 v2, {value}
    v_mov_b32 v3, 1.0
    ds_write_b64 v1, v[2:3]
    s_waitcnt vmcnt(0)
    s_waitcnt lgkmcnt(0)
    s_barrier
    ds_read_b32 v4, v1
    {fillers}
    v_cmp_neq_f32 vcc, 1.0, v4
    {tail}
    s_cbranch_vccz .Lstore
    s_getpc_b64 vcc
    s_add_i32 vcc_lo, vcc_lo, 8
    s_branch .Lsquare
    s_branch .Lstore
.Lsquare:
    v_pk_mul_f32 v[2:3], v[2:3], v[2:3]
    s_setpc_b64 vcc
.Lstore:
    s_waitcnt lgkmcnt(0)
    v_lshrrev_b32 v1, 1, v1
    global_store_dword v1, v2, s[4:5]
    s_endpgm
    """, lds_bytes=512)


@pytest.mark.parametrize("value", ["1.0", "2.0"])
def test_packed_leaf_repair_replays_both_return_paths(tmp_path, value):
    from mica import optimize_binary, repair_waits, verify_equivalence

    image = _packed_leaf_probe(tmp_path, value=value)
    fixed = repair_waits(image, allow_repack=True)
    candidate = optimize_binary(fixed).rebuilt
    assert candidate != fixed and verify_equivalence(fixed, candidate)["verified"]
    for co in (fixed, candidate):
        out = np.zeros(64, dtype=np.float32)
        emulate_co(co, symbol="tier_a_probe", grid=(1, 1, 1), args=(out.copy(), out, 64),
                   check_async=True, async_schedules=3, async_seed=7)
        np.testing.assert_array_equal(out, float(value)**2)
    changed = _packed_leaf_probe(tmp_path, value="4.0")
    with pytest.raises(ValueError):
        verify_equivalence(fixed, repair_waits(changed, allow_repack=True))


@pytest.mark.parametrize("kwargs", [{"tail": "s_nop 3"}, {"reads": 4}])
def test_packed_leaf_refuses_unfunded_branch_delay(tmp_path, kwargs):
    from mica import repair_waits

    image = _packed_leaf_probe(tmp_path, **kwargs)
    with pytest.raises(ValueError, match="independent LDS work"):
        repair_waits(image, allow_repack=True)
