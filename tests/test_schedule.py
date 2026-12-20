import pytest

from tools.compare_schedule import measure


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("name,window", [("gemm_v2", 6), ("decode_gemv", 3)])
def test_schedule(target, name, window):
    result = measure(name, target)
    before, after = result["runs"]
    assert result["exact"]
    assert before["registers"] == after["registers"]
    assert all(r["validator"] == "CHECKED" and r["numpy"]["passed"] for r in result["runs"])
    assert before["compute_after_partial_wait"] == 0
    assert after["compute_after_partial_wait"] == window
    assert after["waits"] == ([0, 3, 2, 1, 0, 3, 2, 1, 0] if name == "gemm_v2"
                              else [6, 4, 2, 0, 0])
