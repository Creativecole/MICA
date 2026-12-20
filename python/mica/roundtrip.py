"""Strict native .text disassembly and byte verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from mica import _native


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
