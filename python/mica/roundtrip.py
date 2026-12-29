"""Strict native .text disassembly and byte verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, fields
from pathlib import Path

from mica import _native

DEFAULT_PERF_LOOP_ITERS = 8


@dataclass(frozen=True)
class RoundtripResult:
    """Verified instructions and an ELF reconstructed with the input's non-code bytes."""

    target: str
    offset: int
    instructions: int
    assembly: str
    text: bytes
    rebuilt: bytes


def roundtrip_co(image: bytes, *, target: str | None = None) -> RoundtripResult:
    """Verify one ELF .text section. Raise ValueError on unsupported or inexact encodings."""
    image = bytes(image)
    arch, start, count, assembly, text = _native.roundtrip_co(image, target)
    rebuilt = image[:start] + text + image[start + len(text):]
    if rebuilt != image:
        raise ValueError("reconstructed ELF differs from the input")
    return RoundtripResult(arch, start, count, assembly, text, rebuilt)


def reencode_text(listing: str) -> bytes:
    """Assemble a canonical MICA listing to raw .text bytes without a source ELF."""
    return _native.reencode_text(listing)


def instruction_coverage(image: bytes, *, target: str | None = None) -> dict[str, tuple[int, int]]:
    """Return `{mnemonic: (decoded, exact)}` counts for an ELF or offload bundle."""
    raw = _native.instruction_coverage(bytes(image), target)
    return {mnem: (counts[0], counts[1]) for mnem, counts in raw.items()}


def _reencode(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="mica reencode", description="Assemble a MICA disasm listing.")
    parser.add_argument("path", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True, help="New raw .text binary")
    args = parser.parse_args(argv)
    try:
        data = reencode_text(args.path.read_text(encoding="utf-8"))
        with args.output.open("xb") as stream:
            stream.write(data)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str]) -> int:
    command = argv[0]
    if command == "reencode":
        return _reencode(argv[1:])
    listing = command == "disasm"
    parser = argparse.ArgumentParser(prog=f"mica {command}", description=(
        "Disassemble verified .text to AMDGPU assembly." if listing else
        "Re-encode .text with MICA and compare every byte. Other ELF data is preserved."
    ))
    parser.add_argument("path", type=Path, help="AMDGPU ELF code object")
    parser.add_argument("--target", choices=["gfx942", "gfx950"], help="Require a matching ELF target")
    parser.add_argument("-o", "--output", type=Path,
                        help="New assembly file" if listing else "New ELF file with re-encoded .text")
    if not listing:
        parser.add_argument("--json", action="store_true", help="Print a JSON verification report")
    args = parser.parse_args(argv[1:])
    as_json = getattr(args, "json", False)
    try:
        result = roundtrip_co(args.path.read_bytes(), target=args.target)
        if args.output:
            # Exclusive creation also protects the input through hard links and symlinks.
            with args.output.open("xb") as stream:
                stream.write(result.assembly.encode() if listing else result.rebuilt)
    except (OSError, ValueError) as exc:
        if as_json:
            print(json.dumps({"verified": False, "error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    if listing:
        if not args.output:
            sys.stdout.write(result.assembly)
    elif as_json:
        print(json.dumps({
            "verified": True, "target": result.target, "section": ".text",
            "text_offset": result.offset, "text_bytes": len(result.text),
            "instructions": result.instructions,
            "text_sha256": hashlib.sha256(result.text).hexdigest(),
            "non_text": "preserved",
        }))
    else:
        print(f"PASS {result.target} .text: {len(result.text)} bytes identical, "
              f"{result.instructions} instructions. Non-code ELF bytes preserved.")
    return 0


def repair_waits(image: bytes, *, allow_repack: bool = False) -> bytes:
    """Strengthen waits at fixed offsets, without claiming equivalence to a racy input.

    With allow_repack, compact integer instructions, fill M0 delays or defer
    packed MFMA reads within a block. Branch offsets and kernel size stay fixed.
    """
    return _native.repair_waits(bytes(image), allow_repack=allow_repack)


def compact_waits(image: bytes) -> bytes:
    """Fold consecutive explicit waits in a single-entry ELF and verify the result."""
    return _native.compact_waits(bytes(image))


@dataclass(frozen=True)
class WaitOptResult:
    """Rewritten ELF bytes and static optimization counts from `optimize_waits`."""

    rebuilt: bytes
    before_instrs: int
    after_instrs: int
    before_waits: int
    after_waits: int
    waits_eliminated: int
    waits_merged: int
    instructions_sunk: int


def optimize_waits(image: bytes) -> WaitOptResult:
    """Eliminate redundant waits, sink waits inside basic blocks, and merge adjacent waits."""
    return _optimize_verified(image, waits_only=True)[0]


@dataclass(frozen=True)
class BinaryOptResult(WaitOptResult):
    branch_waits_moved: int
    load_slots_hoisted: int
    scheduled_ops_moved: int
    cross_block_ops_moved: int
    licm_ops_hoisted: int
    hazard_slots_filled: int
    waits_relaxed: int
    alias_queries: int
    no_alias_proven: int
    nops_removed: int
    nops_shrunk: int
    nop_wait_states_saved: int


def optimize_binary(image: bytes) -> BinaryOptResult:
    """Schedule loads and optimize waits and NOPs in isolated ELF or bundle kernels."""
    return _optimize_verified(image, waits_only=False)[0]


def _optimize_verified(image: bytes, *, waits_only: bool):
    rewrite = _native.optimize_waits if waits_only else _native.optimize_binary
    rebuilt, stats, equivalence = rewrite(bytes(image))
    counts = json.loads(stats)
    if waits_only:
        result = WaitOptResult(rebuilt=rebuilt, **{
            f.name: counts[f.name] for f in fields(WaitOptResult) if f.name != "rebuilt"
        })
    else:
        result = BinaryOptResult(rebuilt=rebuilt, **counts)
    return result, json.loads(equivalence)


class BinaryProfile:
    """Reuse verified code, CFG, register pressure and LDS analysis for one kernel."""

    def __init__(self, image: bytes, *, target: str | None = None, symbol: str | None = None):
        self._handle = _native.prepare_binary(bytes(image), target, symbol)

    def analyze(self) -> dict:
        """Return a fresh copy of the selected kernel's static metrics."""
        return json.loads(self._handle.analysis_json())

    def simulate(self, *, loop_iters: int = DEFAULT_PERF_LOOP_ITERS, waves: int | None = None) -> dict:
        """Run a fresh scoreboard. Check completed before comparing cycle counts."""
        return json.loads(self._handle.simulate_json(loop_iters, waves))

    def timeline(self, *, loop_iters: int = DEFAULT_PERF_LOOP_ITERS,
                 waves: int | None = None, max_events: int = 4000) -> dict:
        """Record bounded events. The event cap is independent of summary.completed."""
        return json.loads(self._handle.timeline_json(loop_iters, waves, max_events))


def _require_complete(report: dict) -> dict:
    if not report["completed"]:
        raise ValueError(f"incomplete performance simulation ({report['stop_reason']})")
    return report


def analyze_binary(image: bytes, *, target: str | None = None, symbol: str | None = None) -> dict:
    """Return static instruction mix, register pressure and occupancy for one kernel."""
    return BinaryProfile(image, target=target, symbol=symbol).analyze()


def simulate_perf(
    image: bytes, *, loop_iters: int = DEFAULT_PERF_LOOP_ITERS, waves: int | None = None,
    target: str | None = None, symbol: str | None = None,
) -> dict:
    """Simulate a single kernel with a positive loop bound. Partial runs set completed=False."""
    return BinaryProfile(image, target=target, symbol=symbol).simulate(loop_iters=loop_iters, waves=waves)


def simulate_perf_timeline(
    image: bytes,
    *,
    loop_iters: int = DEFAULT_PERF_LOOP_ITERS,
    waves: int | None = None,
    max_events: int = 4000,
    target: str | None = None,
    symbol: str | None = None,
) -> dict:
    """Record one kernel's events. Check summary.completed independently of truncated."""
    return BinaryProfile(image, target=target, symbol=symbol).timeline(
        loop_iters=loop_iters, waves=waves, max_events=max_events,
    )
