"""Generate compact CDNA 3 (gfx942) and CDNA 4 (gfx950) decode tables from AMD's
official Machine-Readable GPU ISA XML archive (MIT License).

Usage:
    python -m tools.isagen path/to/AMD_GPU_MR_ISA_XML_*.zip
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "crates" / "mica-isa" / "data"

# Canonical base encoding family mapping from XML EncodingName.
BASE_ENCODING: dict[str, str] = {
    "ENC_SOP1": "SOP1",
    "SOP1_INST_LITERAL": "SOP1",
    "ENC_SOPC": "SOPC",
    "SOPC_INST_LITERAL": "SOPC",
    "ENC_SOPP": "SOPP",
    "ENC_SOPK": "SOPK",
    "SOPK_INST_LITERAL": "SOPK",
    "ENC_SOP2": "SOP2",
    "SOP2_INST_LITERAL": "SOP2",
    "ENC_SMEM": "SMEM",
    "ENC_VOP1": "VOP1",
    "VOP1_INST_LITERAL": "VOP1",
    "VOP1_VOP_DPP": "VOP1",
    "VOP1_VOP_SDWA": "VOP1",
    "ENC_VOPC": "VOPC",
    "VOPC_INST_LITERAL": "VOPC",
    "VOPC_VOP_SDWA_SDST_ENC": "VOPC",
    "ENC_VOP2": "VOP2",
    "VOP2_INST_LITERAL": "VOP2",
    "VOP2_VOP_DPP": "VOP2",
    "VOP2_VOP_SDWA": "VOP2",
    "VOP2_VOP_SDWA_SDST_ENC": "VOP2",
    "ENC_VOP3": "VOP3",
    "VOP3_SDST_ENC": "VOP3SD",
    "ENC_VOP3P": "VOP3P",
    "VOP3P_MFMA": "VOP3P_MFMA",
    "ENC_VOP3PX2": "VOP3PX2",
    "ENC_DS": "DS",
    "ENC_MUBUF": "MUBUF",
    "ENC_MTBUF": "MTBUF",
    "ENC_FLAT": "FLAT",
    "ENC_FLAT_GLBL": "GLOBAL",
    "ENC_FLAT_SCRATCH": "SCRATCH",
}

MANDATORY_LITERAL_RAW = {
    "SOPK_INST_LITERAL",
    "VOP2_INST_LITERAL",
}


def extract_target(xml_bytes: bytes, target_name: str) -> dict[str, Any]:
    """Extracts a compact deterministic decode table from one AMD ISA XML file."""
    root = ET.fromstring(xml_bytes)
    isa = root.find("ISA")
    if isa is None:
        raise ValueError("missing <ISA> root element")

    # Map (base_family, opcode) -> canonical entry
    # Prefer base non-variant encoding entries when an instruction appears in multiple variants.
    entries: dict[tuple[str, int], dict[str, Any]] = {}
    has_non_lit: set[tuple[str, int]] = set()
    has_lit_only: set[tuple[str, int]] = set()

    for ins in isa.findall("Instructions/Instruction"):
        raw_name = (ins.findtext("InstructionName") or "").strip()
        if not raw_name:
            continue
        mnem = raw_name.lower()

        for ie in ins.findall("InstructionEncodings/InstructionEncoding"):
            raw_enc = (ie.findtext("EncodingName") or "").strip()
            op_text = ie.findtext("Opcode")
            if raw_enc not in BASE_ENCODING or op_text is None:
                continue
            fam = BASE_ENCODING[raw_enc]
            opcode = int(op_text)
            key = (fam, opcode)

            if raw_enc in MANDATORY_LITERAL_RAW:
                has_lit_only.add(key)
            else:
                has_non_lit.add(key)

            # Skip variant-only copies if we already captured the base encoding.
            is_variant = raw_enc.endswith(("_LITERAL", "_DPP", "_SDWA", "_SDWA_SDST_ENC"))
            if key in entries and is_variant:
                continue

            operands: list[dict[str, Any]] = []
            for o in ie.findall("Operands/Operand"):
                fname = (o.findtext("FieldName") or "").strip().lower()
                if not fname:
                    continue
                size_bits = int(o.findtext("OperandSize") or "32")
                dwords = max(1, (size_bits + 31) // 32)
                op_type = (o.findtext("OperandType") or "").strip()
                fmt = (o.findtext("DataFormatName") or "").strip()
                is_out = o.get("Output", "false").lower() == "true"
                is_in = o.get("Input", "false").lower() == "true"
                operands.append(
                    {
                        "field": fname,
                        "dwords": dwords,
                        "out": is_out,
                        "in": is_in,
                        "kind": op_type,
                        "fmt": fmt,
                    }
                )

            entries[key] = {
                "fam": fam,
                "op": opcode,
                "mnem": mnem,
                "lit": False,
                "ops": operands,
            }

    for key in has_lit_only - has_non_lit:
        if key in entries:
            entries[key]["lit"] = True

    # Sort deterministically for clean diffs.
    sorted_ops = sorted(entries.values(), key=lambda e: (e["fam"], e["op"]))
    return {
        "target": target_name,
        "instruction_entries": len(sorted_ops),
        "ops": sorted_ops,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate mica-isa JSON tables from AMD ISA XML zip")
    parser.add_argument("zip_path", type=Path, help="Path to AMD_GPU_MR_ISA_XML_*.zip")
    args = parser.parse_args(argv)

    if not args.zip_path.exists():
        print(f"error: archive not found: {args.zip_path}", file=sys.stderr)
        return 2

    targets = [
        ("amdgpu_isa_cdna3.xml", "gfx942"),
        ("amdgpu_isa_cdna4.xml", "gfx950"),
    ]
    with zipfile.ZipFile(args.zip_path) as zf:
        for xml_name, target_name in targets:
            raw = zf.read(xml_name)
            table = extract_target(raw, target_name)
            out_dir = DATA_DIR / target_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / "isa_table.json"
            out_file.write_text(
                json.dumps(table, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            print(
                f"Generated {out_file.relative_to(ROOT)}: "
                f"{table['instruction_entries']} encoding entries ({out_file.stat().st_size // 1024} KiB)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
