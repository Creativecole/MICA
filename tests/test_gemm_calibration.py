import pytest

from mica.autotune import GemmCalibration, build_gemm_dispatch_table
from tools.calibrate_gemm import fit


def test_stream_fit_and_units():
    rates = fit("gfx942", 1500, 3, 15, 1_000_256)
    assert rates.bandwidth_gbs == 1000
    assert rates.stage_cycles(3000, 1000) == 7500
    assert rates.stage_cycles(3000, 4_000_000) == 10500
    with pytest.raises(ValueError):
        fit("gfx942", 1500, 3, 2, 1_000_256)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            GemmCalibration("gfx942", 1500, bad, 3)
    with pytest.raises(ValueError, match="target mismatch"):
        build_gemm_dispatch_table([], target="gfx950", calibration=rates)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_calibration_charges_each_stage_and_can_change_choice(target):
    m, n, k = 32, 4096, 4096

    def choose(delay):
        rates = GemmCalibration(target, 1500, 5000, delay)
        table = build_gemm_dispatch_table([(m, n, k)], target=target, calibration=rates)
        assert table["hardware"] == "NOT_RUN"
        row = table["shapes"][f"{m}x{n}x{k}"]
        assert row["estimated_us"] == row["estimated_total_cycles"] / 1500
        assert row["main_bytes"] + row["reduce_bytes"] == 2*(m+n)*k + 4*m*n + 2*row["workspace_bytes"]
        return row

    split = choose(0.1)
    assert split["split_k"] > 1 and split["estimated_reduce_cycles"] >= 150
    assert choose(100)["split_k"] == 1
