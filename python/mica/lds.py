"""Instruction-specific Wave64 LDS arbitration estimates."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from mica import _native
from mica.layout import BankConflictReport


@dataclass(frozen=True)
class LdsInstructionReport(BankConflictReport):
    """Effective banks and per-request width. Inactive phases have zero ways."""

    baseline_cycles: int
    excess_cycles: int


def analyze_lds_instruction(
    opcode: str,
    byte_offsets: Sequence[int | None],
    *,
    target: str,
    second_offsets: Sequence[int | None] | None = None,
) -> LdsInstructionReport:
    """Estimate SQ_LDS_BANK_CONFLICT for one DS instruction on one wave.

    Give final byte addresses in lane order. None masks a lane. Omitted trailing
    lanes are inactive. For read2/write2 supply both address vectors in issue
    order. Identical dwords count once even for writes, independent of races.
    """
    data = json.loads(_native.analyze_lds_json(target, opcode, byte_offsets, second_offsets))
    phases = tuple(data.pop("phase_details"))
    excess = sum(max(0, ways - 1) for ways in phases)
    return LdsInstructionReport(
        **data, phase_details=phases, max_way_conflict=max(phases),
        conflict_free=excess == 0, excess_cycles=excess,
    )
