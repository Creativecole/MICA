"""Offline replay of measured LDS counters and instruction geometry regressions."""

import json

import pytest

from mica import analyze_lds_instruction
from tools.check_tilecert_lds import FIXTURE, predict

DATA = json.loads(FIXTURE.read_text())
CASES = [(name, target, value) for name, record in DATA["records"].items()
         for target, value in record["counters"].items()]


@pytest.mark.parametrize("name,target,cycles", CASES)
def test_public_rocprof_counter(name, target, cycles):
    row = DATA["records"][name]
    report = predict(target, row["opcode"], row["mask"], row["addresses"], row["second"])
    assert report.excess_cycles == cycles
    assert report.conflict_free == (cycles == 0)


def test_public_counter_inventory():
    assert DATA["counter"] == "SQ_LDS_BANK_CONFLICT"
    assert sum(t == "gfx942" for _, t, _ in CASES) == 17
    assert sum(t == "gfx950" for _, t, _ in CASES) == 21


def test_wide_store_and_read_use_different_ports():
    addresses = [8 * lane for lane in range(64)]
    read = analyze_lds_instruction("ds_read_b64", addresses, target="gfx950")
    write = analyze_lds_instruction("ds_write_b64", addresses, target="gfx950")
    assert (read.banks, read.phase_details) == (64, (1, 1))
    assert (write.banks, write.phase_details) == (32, (1, 1, 1, 1))


def test_mask_preserves_quad_positions():
    addresses = [None] * 64
    addresses[0], addresses[12] = 0, 256
    assert analyze_lds_instruction("ds_read_b128", addresses, target="gfx942").conflict_free
    assert analyze_lds_instruction("ds_read_b128", addresses, target="gfx950").phase_details == (2, 0, 0, 0)
    assert analyze_lds_instruction("ds_read_b32", [None] * 64, target="gfx950").phase_details == (0, 0)


@pytest.mark.parametrize("opcode,first,second", [
    ("ds_read_b32", [], None),
    ("ds_read_b32", [0] * 65, None),
    ("ds_write_b32", [2], None),
    ("ds_read_b32", [0], [0]),
    ("ds_read2_b32", [0], None),
    ("ds_write2_b64", [0], [None]),
    ("ds_write2_b64", [0], [0, 8]),
    ("ds_swizzle_b32", [0], None),
])
def test_invalid_requests(opcode, first, second):
    with pytest.raises(ValueError):
        analyze_lds_instruction(opcode, first, target="gfx942", second_offsets=second)
