"""Low-precision storage, offline reports and external object coverage."""
import json

import numpy as np
import pytest

from kernels.gemm_v2_lds_mfma import gemm_v2_grid
from kernels.vadd import build_vadd
from mica import compile
from mica.emu import fp8_bits
from tools import check_co_compat, trace_view
from tools.run_emu_diff import run_case


@pytest.mark.parametrize("target,one,maximum,nan,minus_zero", [
    ("gfx942", 64, 127, 128, 0), ("gfx950", 56, 126, 127, 128),
])
def test_fp8_rounding(target, one, maximum, nan, minus_zero):
    values = [0., -0., 1., -1., 1.0625, 1.1875, np.inf, -np.inf, np.nan]
    np.testing.assert_array_equal(fp8_bits(values, target),
                                  [0, minus_zero, one, one+128, one, one+2,
                                   maximum, maximum+128, nan])
    step = 2.0 ** (-10 if target == "gfx942" else -9)
    np.testing.assert_array_equal(fp8_bits([step/2, step, 1.5*step, 7.5*step], target),
                                  [0, 1, 2, 8])


def test_fp8_grid():
    assert gemm_v2_grid(64, 128, 64, dtype="fp8") == (2, 1, 1)
    with pytest.raises(ValueError):
        gemm_v2_grid(64, 64, 32, dtype="fp8")
    with pytest.raises(ValueError):
        gemm_v2_grid(64, 64, 32, dtype="fp4")


def test_viewer(tmp_path):
    report = tmp_path / "report.json"
    report.write_text('{"results":[]}')
    with pytest.raises(ValueError, match="No trace"):
        trace_view.render([report])
    case = run_case("vadd", "gfx942", 7, trace=True)
    case["kernel"] = "</script><script>bad()</script>"
    report.write_text(json.dumps({"results": [case]}))
    html = trace_view.render([report])
    assert case["kernel"] not in html
    payload = html.split('id="data">')[1].split("</script>")[0]
    assert json.loads(payload) == json.loads(report.read_text())["results"]


def test_viewer_pipeline_before_after_and_cli(tmp_path):
    from mica import benchmark_binary, optimize_binary

    orig = compile(build_vadd()).emit_co()
    opt = optimize_binary(orig).rebuilt
    orig_p, opt_p = tmp_path / "orig.co", tmp_path / "opt.co"
    orig_p.write_bytes(orig)
    opt_p.write_bytes(opt)

    # 1. Direct CLI `--pipeline orig.co opt.co -o pipe.html` with XSS-safe label escaping.
    out_html = tmp_path / "pipe.html"
    bad_label = "</script><img src=x>"
    assert (
        trace_view.main(
            ["--pipeline", str(orig_p), str(opt_p), "--label", bad_label, "--loop-iters", "2", "-o", str(out_html)]
        )
        == 0
    )
    html = out_html.read_text(encoding="utf-8")
    assert bad_label not in html
    captures = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert len(captures) == 1
    assert captures[0]["kind"] == "pipeline"
    assert captures[0]["pipeline"]["before"]["issues"]
    assert captures[0]["pipeline"]["after"]["issues"]
    assert captures[0]["pipeline"]["before"]["summary"]["loop_iters"] == 2

    # 2. Rendering directly from `benchmark_binary(..., include_timeline=True)` JSON report.
    bench_p = tmp_path / "bench.json"
    bench_p.write_text(json.dumps(benchmark_binary(orig, opt, include_timeline=True)), encoding="utf-8")
    html_from_bench = trace_view.render([bench_p])
    caps2 = json.loads(html_from_bench.split('id="data">')[1].split("</script>")[0])
    assert caps2[0]["kind"] == "pipeline"
    assert caps2[0]["pipeline"]["before"]["summary"]["target"] == "gfx942"
    assert caps2[0]["pipeline"]["after"]["summary"]["target"] == "gfx942"
    direct = trace_view.build_pipeline_capture(orig, opt)
    assert direct["pipeline"] == caps2[0]["pipeline"]


def test_compat_batch_preserves_failures(tmp_path):
    good = compile(build_vadd()).save_co(tmp_path / "valid.co")
    bad = tmp_path / "invalid.co"
    bad.write_bytes(b"")
    out = tmp_path / "report.json"
    assert check_co_compat.main([str(bad), str(good), "-o", str(out)]) == 1
    failed, passed = json.loads(out.read_text())["results"]
    assert not failed["passed"] and failed["error"]
    assert passed["passed"] and passed["instructions"] > 0
    assert passed["kernels"][0]["decoded_ok"] and passed["execution"] == "NOT_RUN"


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_all_finite_fp8_codes_through_gemm(target):
    from kernels.gemm_v2_lds_mfma import build_gemm_v2_lds_mfma

    codes = np.arange(256, dtype=np.uint8)
    fnuz = target == "gfx942"
    codes = codes[codes != 128] if fnuz else codes[(codes & 127) != 127]
    exponent = ((codes & 127) >> 3).astype(int)
    fraction = (codes & 7).astype(np.float32) / 8
    normal = np.ldexp(1 + fraction, exponent - (8 if fnuz else 7))
    values = np.where(exponent == 0, fraction / (128 if fnuz else 64), normal)
    values = np.copysign(values, np.where(codes >= 128, -1., 1.)).astype(np.float32)
    np.testing.assert_array_equal(fp8_bits(values, target), codes)
    # Identity B exposes every decoded A element directly at the FP32 output.
    a = np.resize(codes, (64, 64))
    b = fp8_bits(np.eye(64), target)
    out = np.full((64, 64), np.nan, dtype=np.float32)
    kernel = compile(build_gemm_v2_lds_mfma(target=target, dtype="fp8"))
    kernel.emulate(grid=(1, 1, 1), args=(a, b, out, 64, 64, 1, 64))
    np.testing.assert_array_equal(out, np.resize(values, out.shape))
