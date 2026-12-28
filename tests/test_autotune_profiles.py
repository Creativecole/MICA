"""Autotuning must compare complete measurements for the requested architecture."""

import pytest

import mica.autotune as tuner
from kernels.vadd import build_vadd


def test_wrong_arch_never_reaches_validation_or_timing():
    def unexpected(*args):
        pytest.fail("wrong-target candidate reached a callback")

    report = tuner.autotune_kernel(
        lambda cfg, target: build_vadd(target="gfx942"), [{}], target="gfx950",
        validate_fn=unexpected, gpu=True, gpu_bench_fn=unexpected,
    )
    assert report.candidates[0].status == "rejected"
    assert "target mismatch" in report.candidates[0].error
    assert not report.pareto_indices and report.hardware == "NOT_RUN"


@pytest.fixture
def empty_profiles():
    tuner.clear_gemm_profile_cache()
    yield
    tuner.clear_gemm_profile_cache()


def test_incomplete_runs_do_not_enter_pareto_or_cache(monkeypatch, empty_profiles):
    def capped(self, **kwargs):
        return {"completed": False, "stop_reason": "step_limit"}

    with monkeypatch.context() as patch:
        patch.setattr(tuner.BinaryProfile, "simulate", capped)
        report = tuner.autotune_kernel(lambda cfg, target: build_vadd(target=target), [{}])
        assert report.candidates[0].status == "failed"
        assert "step_limit" in report.candidates[0].error
        assert report.pareto_indices == ()
        with pytest.raises(ValueError, match="step_limit"):
            tuner.build_gemm_dispatch_table([(32, 128, 64)])
    assert tuner.build_gemm_dispatch_table([(32, 128, 64)])["shapes"]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_dispatch_reuses_only_static_profiles(target, empty_profiles, monkeypatch):
    from copy import deepcopy
    from mica import _native

    compiled, prepared = [], []
    compile_kernel, prepare = tuner.compile, _native.prepare_binary

    def count_compile(kernel, **kwargs):
        compiled.append(kernel.name)
        return compile_kernel(kernel, **kwargs)

    def count_prepare(*args):
        prepared.append(1)
        return prepare(*args)

    monkeypatch.setattr(tuner, "compile", count_compile)
    monkeypatch.setattr(_native, "prepare_binary", count_prepare)
    shapes = [(32, 4096, 4096), (32, 4096, 8192)]
    table = tuner.build_gemm_dispatch_table(shapes, target=target)
    assert len(prepared) == len(compiled) > 1
    count = len(compiled)
    expected = deepcopy(table)
    for row in table["shapes"].values():
        row["tile"][0] = row["waves"][0] = 0
        row["instructions"] = 0
    assert tuner.build_gemm_dispatch_table(shapes, target=target) == expected
    rates = tuner.GemmCalibration(target, 1500, 4000, 100)
    calibrated = tuner.build_gemm_dispatch_table(shapes, target=target, calibration=rates)
    assert all(r["split_k"] == 1 and "estimated_us" in r for r in calibrated["shapes"].values())
    assert len(compiled) == len(prepared) == count
    unoptimized = tuner.build_gemm_dispatch_table(shapes, target=target, optimize=False)
    assert all(r["equivalence_verified"] is None for r in unoptimized["shapes"].values())
    assert len(compiled) > count
    tuner.clear_gemm_profile_cache()
    compiled.clear()
    assert tuner.build_gemm_dispatch_table(shapes, target=target) == expected
    assert len(compiled) == count


def test_profile_target_and_epilogue_are_part_of_cache_key(empty_profiles):
    for target in ("gfx950", "gfx942"):
        for epilogue, dtype in (("none", "fp32"), ("bias", "bf16")):
            kwargs = dict(target=target, epilogue=epilogue, out_dtype=dtype)
            shapes = [(32, 128, 64), (32, 4096, 8192)]
            warm = tuner.build_gemm_dispatch_table(shapes, **kwargs)
            tuner.clear_gemm_profile_cache()
            assert tuner.build_gemm_dispatch_table(shapes, **kwargs) == warm
