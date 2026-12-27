"""Z3 BitVec IR address safety verification and negative counterexample replay tests."""

from __future__ import annotations

import json
import os
from collections import Counter

import pytest

from mica.verify_address import (
    NEGATIVE_CASE_IDS,
    SUPPORTED_KERNELS,
    SUPPORTED_TARGETS,
    VARIANT_WGSIZES,
    _import_z3,
    check_preconditions_vacuity,
    replay_address_counterexample,
    run_negative_case,
    verify_all_kernels,
    verify_kernel_address_safety,
    verify_physical_ir_unsupported_check,
)
from mica.verify_artifact import default_repo_root, kernel_targets

ROOT = default_repo_root()
REQUIRE_FORMAL = os.getenv("MICA_REQUIRE_FORMAL") == "1"


def _require_z3() -> None:
    if _import_z3() is not None:
        return
    if REQUIRE_FORMAL:
        pytest.fail("MICA_REQUIRE_FORMAL=1 but `z3-solver` is not installed")
    pytest.skip("z3-solver not installed (install with `uv sync --extra verify` or set MICA_REQUIRE_FORMAL=1)")


@pytest.mark.parametrize("kernel_key,target", [(k, t) for k in SUPPORTED_KERNELS for t in kernel_targets(k)])
def test_kernel_address_safety_proved_on_compiled_ir(kernel_key: str, target: str) -> None:
    _require_z3()
    cert = verify_kernel_address_safety(kernel_key, target=target, repo_root=ROOT)
    assert cert["status"] == "PROVED", f"{kernel_key} ({target}) failed: {cert['counterexamples']}"
    assert cert["preconditions_satisfiable"] is True
    assert isinstance(cert.get("preconditions_witness"), dict) and len(cert["preconditions_witness"]) > 0
    assert cert["counterexamples"] == []
    assert cert["unsupported_properties"] == []
    cov = cert["coverage"]
    assert cov["ir_verified"] is True
    assert cov["host_only"] is False
    assert cov["total_obligations"] > 0
    assert cov["proved_obligations"] == cov["total_obligations"]
    assert cov["unsupported_obligations"] == 0
    assert cov["total_memory_ops"] > 0
    assert cov["proved_memory_ops"] == cov["total_memory_ops"]
    assert cov["unmodeled_ops"] == 0


def test_extended_address_proofs() -> None:
    """Check the nightly batch against the target coverage declared in the manifest."""
    _require_z3()
    manifest = json.loads((ROOT / "formal/specs/coverage_manifest.json").read_text(encoding="utf-8"))
    expected = Counter()
    for key in manifest["required_kernels"]:
        targets = manifest["kernel_targets"].get(key, manifest["required_targets"])
        expected.update(targets)
        if key in VARIANT_WGSIZES:
            expected.update(targets)

    proofs = verify_all_kernels(include_variants=True)
    assert Counter(p["target"] for p in proofs) == expected
    for proof in proofs:
        case = (proof["kernel_symbol"], proof["target"])
        assert proof["status"] == "PROVED", (case, proof["status"], proof["counterexamples"])
        assert proof["preconditions_satisfiable"] is True, case
    # A repeated default proof must not fill a missing variant's slot.
    assert len({p["input_artifact"]["sha256"] for p in proofs}) == len(proofs)


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
def test_kernel_variants_non_pow2_wgsize_and_single_wave_decode(target: str) -> None:
    _require_z3()
    for kernel_key, kw in (
        ("vadd", {"wgsize": 192}),
        ("gemm_v1", {"wgsize": 192}),
        ("decode_gemv", {"wgsize": 64}),
    ):
        cert = verify_kernel_address_safety(kernel_key, target=target, repo_root=ROOT, **kw)
        assert cert["status"] == "PROVED", f"{kernel_key} {kw} ({target}): {cert['counterexamples']}"
        assert cert["preconditions_satisfiable"] is True
        assert cert["coverage"]["ir_verified"] is True


@pytest.mark.parametrize("case_id", NEGATIVE_CASE_IDS)
def test_negative_address_case_finds_replayable_sat_counterexample(case_id: str) -> None:
    _require_z3()
    res = run_negative_case(case_id)
    assert res["solver_status"] == "SAT", res
    assert res["passed"] is True, res
    assert isinstance(res["counterexample"], dict) and len(res["counterexample"]) > 0
    replay = replay_address_counterexample(case_id, res["counterexample"])
    assert replay["violation_reproduced"] is True, replay


def test_saved_counterexample_corpus_replays_without_z3() -> None:
    # Pure-Python replay must reproduce every saved negative counterexample even without Z3!
    corpus_path = ROOT / "formal" / "counterexamples" / "address_counterexamples.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    assert corpus["all_passed"] is True
    seen = set()
    for item in corpus["cases"]:
        cid = item["case_id"]
        seen.add(cid)
        replay = replay_address_counterexample(cid, item["counterexample"])
        assert replay["violation_reproduced"] is True, f"saved replay failed for {cid}: {replay}"
    assert set(NEGATIVE_CASE_IDS).issubset(seen)


def test_vacuous_preconditions_and_unrecognized_opcode_fail_closed() -> None:
    _require_z3()
    vac = check_preconditions_vacuity(lambda z3: [z3.BitVec("x", 32) == 1, z3.BitVec("x", 32) == 2])
    assert vac["status"] == "FAILED"
    assert vac["preconditions_satisfiable"] is False

    bad_ir = {
        "name": "unmodeled_op_kernel",
        "target": "Gfx942",
        "wgsize": 64,
        "lds_bytes": 0,
        "args": [],
        "values": [],
        "instrs": [
            {
                "mnemonic": "v_unmodeled_addr_op",
                "label": None,
                "dsts": [{"Phys": {"file": "V", "start": 1, "count": 1}}],
                "srcs": [{"Phys": {"file": "V", "start": 0, "count": 1}}],
                "mods": [],
            }
        ],
        "user_sgpr_count": 2,
        "workgroup_ids": [True, False, False],
    }
    res = verify_physical_ir_unsupported_check(bad_ir)
    assert res["status"] == "UNSUPPORTED"


def test_unsupported_variant_cannot_certify_the_default_kernel():
    _require_z3()
    with pytest.raises(ValueError, match="no address contract for wgsize"):
        verify_kernel_address_safety("gemm_v5", wgsize=64)
    with pytest.raises(ValueError, match="no address contract for k_unroll"):
        verify_kernel_address_safety("vadd", k_unroll=4)


def _test_state():
    _require_z3()
    from mica.address.model import SymVal
    from mica.address.state import SymbolicState

    z3 = _import_z3()
    tid = z3.BitVec("tid", 32)
    return SymbolicState(z3, {"workgroup_ids": []}, kernarg_vals={}, wgid_vals={},
                         tid_val=SymVal(bv=tid), tid_bv=tid, wgsize=64)


def _instruction(name, dst, *sources):
    from mica.address.state import Instruction

    return Instruction(0, name, [dst], sources, set(), 0, None, "body", [], [], False)


def test_right_shift_does_not_propagate_alignment_from_only_the_high_part():
    from mica.address.bitwise import shift_right
    from mica.address.model import SymVal

    state = _test_state()
    z3 = state.z3
    src = {"Phys": {"file": "S", "start": 4, "count": 1}}
    state.regs["S", 4] = SymVal(
        bv=z3.BitVecVal(258, 32), exact=z3.IntVal(258), aligned_hi=z3.IntVal(256),
        aligned_mod=256, aligned_lo=state._const_sym(2),
    )
    shift_right(state, _instruction("s_lshr_b32", src, src, {"Int": 1}))
    shifted = state.regs["S", 4]
    assert z3.simplify(shifted.exact).as_long() == 129
    assert state._align_of(shifted) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_sgpr_overwrite_invalidates_saved_mask_on_only_its_path(reverse):
    from mica.address.masks import restore_exec, save_exec
    from mica.address.model import UnsupportedError

    state = _test_state()
    pair = {"Phys": {"file": "S", "start": 4, "count": 2}}
    mask = {"Named": "exec"}
    save_exec(state, _instruction("s_and_saveexec_b64", pair, {"Named": "vcc"}))
    sources = [mask, pair] if reverse else [pair, mask]
    branch = state.clone()
    branch._write_register("S", 5, branch._const_sym(0))
    with pytest.raises(UnsupportedError, match="unrecorded mask"):
        restore_exec(branch, _instruction("s_or_b64", mask, *sources))
    restore_exec(state, _instruction("s_or_b64", mask, *sources))
    assert state.z3.is_true(state.exec_bv)


def test_conditional_m0_write_does_not_kill_upward_exposed_use():
    from mica.address.control_flow import _segment_uses_defs

    instructions = [
        {"mnemonic": "s_cbranch_execz", "srcs": [{"Label": "join"}]},
        {"mnemonic": "s_mov_b32", "dsts": [{"Named": "M0"}]},
        {"label": "join"},
        {"mnemonic": "buffer_load_dword", "mods": [{"Flag": "lds"}]},
    ]
    reads, writes = _segment_uses_defs(instructions, 0, 3)
    assert ("m0", 0) in reads and ("m0", 0) not in writes


def test_unvisited_kernarg_load_prevents_address_proof(monkeypatch):
    _require_z3()
    from mica import verify_address as va

    z3 = _import_z3()
    ctx = va._build_kernel_context(z3, "vadd", target="gfx942")
    execute = va.ControlFlow.execute

    def omit_kernarg_loads(flow):
        execute(flow)
        flow.machine.kernarg_pcs.clear()

    monkeypatch.setattr(va.ControlFlow, "execute", omit_kernarg_loads)
    result = va._execute_and_verify_program(z3, ctx, 10000)
    assert result.status == "UNSUPPORTED" and not result.coverage["ir_verified"]
    assert any(row["id"].startswith("unvisited_mem_pc") for row in result.unsupported)


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
@pytest.mark.parametrize("head_dim,causal", [(64, True), (128, False), (128, True)])
def test_flash_attention_contract_variants(target, head_dim, causal):
    _require_z3()
    cert = verify_kernel_address_safety("flash_attention", target=target, head_dim=head_dim, causal=causal)
    assert cert["status"] == "PROVED", cert["counterexamples"]


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
@pytest.mark.parametrize(
    "head_dim,causal,gqa_ratio,double_buffer",
    [(64, True, 2, True), (128, True, 1, True), (64, False, 1, False)],
)
def test_flash_attention_mfma_contract_variants(target, head_dim, causal, gqa_ratio, double_buffer):
    _require_z3()
    cert = verify_kernel_address_safety(
        "flash_attention_mfma",
        target=target,
        head_dim=head_dim,
        causal=causal,
        gqa_ratio=gqa_ratio,
        double_buffer=double_buffer,
    )
    assert cert["status"] == "PROVED", (cert["counterexamples"], cert["unsupported"])


def test_loop_exit_join_widening_rejects_address_use():
    """Widening a disagreeing register at a loop-exit join must remain sound if used in an address."""
    import copy

    _require_z3()
    from mica import verify_address as va

    z3 = _import_z3()
    ctx = va._build_kernel_context(z3, "flash_attention_mfma", target="gfx942", head_dim=64, double_buffer=True)
    pp = copy.deepcopy(ctx.physical_program)
    instrs = pp["instrs"]
    # Find the loop-carried scalar incremented by 16 (`kv_base_s`), which differs between the
    # prologue skip (0) and the loop fallthrough (32 * iters) entering `.L_fam_drain0`.
    disagree_sgpr = None
    for ins in instrs:
        if ins.get("mnemonic") == "s_add_u32" and ins.get("srcs") and ins["srcs"][-1] == {"Int": 16}:
            disagree_sgpr = ins["dsts"][0]
            break
    assert disagree_sgpr is not None
    # Inject `v_add_u32 vaddr, vaddr, disagree_sgpr` right before the first `ds_read` in `.L_fam_drain0`.
    drain_idx = next(i for i, ins in enumerate(instrs) if ins.get("label") == ".L_fam_drain0")
    read_idx = next(i for i in range(drain_idx, len(instrs)) if str(instrs[i].get("mnemonic", "")).startswith("ds_read_"))
    vaddr = instrs[read_idx]["srcs"][0]
    instrs.insert(read_idx, {"mnemonic": "v_add_u32", "dsts": [vaddr], "srcs": [disagree_sgpr, vaddr], "mods": []})
    ctx = copy.copy(ctx)
    ctx.physical_program = pp
    result = va._execute_and_verify_program(z3, ctx, 10000)
    assert result.status == "FAILED"
    assert result.counterexamples


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
@pytest.mark.parametrize("gqa", [2, 4, 8])
def test_grouped_query_contract_covers_every_valid_head(gqa, target):
    _require_z3()
    z3 = _import_z3()
    q, kv = z3.Ints("q kv")
    s = z3.Solver()
    s.add(kv > 0, q >= 0, q < kv * gqa, z3.Not(z3.And(q / gqa >= 0, q / gqa < kv)))
    assert s.check() == z3.unsat
    cert = verify_kernel_address_safety("paged_attention", target=target, gqa_ratio=gqa)
    assert cert["status"] == "PROVED", cert["counterexamples"]


@pytest.mark.parametrize("double_buffer", [True, False])
def test_gemm_v5_all_registered_tiles(double_buffer):
    from dataclasses import replace

    from kernels import GEMM_V5_PRESETS
    from mica.verify_regalloc import verify_kernel_regalloc

    _require_z3()
    for key, preset in GEMM_V5_PRESETS.items():
        cfg = replace(preset, double_buffer=double_buffer)
        addr = verify_kernel_address_safety("gemm_v5", target=cfg.target, cfg=cfg)
        reg = verify_kernel_regalloc("gemm_v5", target=cfg.target, cfg=cfg)
        assert addr["status"] == "PROVED", (key, addr["counterexamples"])
        assert reg["status"] == "CHECKED", (key, reg["counterexamples"])
        assert addr["input_artifact"]["canonical_inputs"]["co_sha256"] == reg["input_artifact"]["canonical_inputs"]["co_sha256"]


def test_gemm_v5_unsupported_config_cannot_use_default_contract():
    from kernels import GemmV5Config

    _require_z3()
    with pytest.raises(ValueError, match="address contract"):
        verify_kernel_address_safety("gemm_v5", cfg=GemmV5Config(split_k=2))
    with pytest.raises(ValueError, match="target"):
        verify_kernel_address_safety("gemm_v5", cfg=GemmV5Config(target="gfx950"))


def _check_variant(kernel, target, **options):
    from mica.verify_regalloc import verify_kernel_regalloc

    _require_z3()
    addr = verify_kernel_address_safety(kernel, target=target, **options)
    reg = verify_kernel_regalloc(kernel, target=target, **options)
    assert addr["status"] == "PROVED", (addr["unsupported_properties"], addr["counterexamples"])
    assert addr["preconditions_satisfiable"] is True
    cov = addr["coverage"]
    assert cov["total_memory_ops"] == cov["proved_memory_ops"] > 0
    assert reg["status"] == "CHECKED", reg["counterexamples"]
    inputs = addr["input_artifact"]["canonical_inputs"]
    assert inputs["co_sha256"] == reg["input_artifact"]["canonical_inputs"]["co_sha256"]


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
@pytest.mark.parametrize("options", [
    dict(head_dim=128, dtype="fp16", gqa_ratio=8, split_kv=16),
    dict(head_dim=128, dtype="bf16", block_size=4, split_kv=2),
    dict(head_dim=64, use_dpp=False, page_loop=False),
    dict(head_dim=128, split_kv=8, merge=True),
])
def test_paged_decode_address_proofs(target, options):
    _check_variant("paged_attention", target, **options)


@pytest.mark.parametrize("mutation", ["page_start", "page_step", "page_limit", "invalid_slot", "token_step", "tail_store"])
def test_paged_loop_rejects_incorrect_physical_addresses(mutation):
    from mica.address.contracts import _build_kernel_context
    from mica.verify_address import _execute_and_verify_program

    _require_z3()
    z3 = _import_z3()
    ctx = _build_kernel_context(z3, "paged_attention", target="gfx942", split_kv=4)
    ins = ctx.physical_program["instrs"]
    labels = {op["label"]: pc for pc, op in enumerate(ins) if op.get("label")}
    end = labels[".L_pa_done"]
    if mutation == "page_start":
        ins[labels[".L_pa_page"] - 1]["srcs"][0] = {"Int": 0}
    elif mutation == "invalid_slot":
        # Even a slot within the table allocation can lie beyond context_lens.
        load = next(op for op in ins[labels[".L_pa_page"]:] if op["mnemonic"] == "s_load_dword")
        load["srcs"][1] = {"Int": 4}
    elif mutation == "page_step":
        ins[end - 2]["srcs"][1] = {"Int": 0}
    elif mutation == "page_limit":
        ins[labels[".L_pa_page"] + 1]["srcs"][1] = {"Int": 65535}
    elif mutation == "token_step":
        ins[end - 5]["srcs"][1] = {"Int": 512}
    else:
        store = next(op for op in reversed(ins) if op["mnemonic"] == "buffer_store_dword")
        store["mods"].append({"KeyVal": {"key": "offset", "value": "264"}})
    result = _execute_and_verify_program(z3, ctx, 5000)
    assert result.status in ("FAILED", "UNSUPPORTED")


@pytest.mark.parametrize("target,kind", [("gfx942", "fp8"), ("gfx950", "fp8"), ("gfx950", "mxfp4")])
@pytest.mark.parametrize("double_buffer", [False, True])
def test_low_precision_gemm_v5_contract(target, kind, double_buffer):
    from kernels import GemmV5Config

    cfg = GemmV5Config(tile_m=64, tile_n=64, tile_k=128, input_dtype=kind,
                       target=target, double_buffer=double_buffer)
    _check_variant("gemm_v5", target, cfg=cfg)


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
@pytest.mark.parametrize("kind", ["bf16", "fp8"])
def test_grouped_gemm_v5_contract(target, kind):
    from kernels import GemmV5Config

    cfg = GemmV5Config(tile_m=64, tile_n=64, target=target, input_dtype=kind)
    _check_variant("gemm_v5", target, cfg=cfg, grouped=True)


@pytest.mark.parametrize("target", SUPPORTED_TARGETS)
def test_bf16_decode_proofs_cover_same_image(target):
    _check_variant("decode_gemv", target, dtype="bf16")
    _check_variant("decode_gemv", target, dtype="bf16x2")
