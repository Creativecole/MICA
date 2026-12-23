"""Measure static queue overlap and verify identical CPU results."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from kernels.decode_gemv import build_decode_gemv
from mica import compile
from mica.verify_regalloc import validate_compiled_regalloc
from tools.run_emu_diff import compare, make_case


def measure(name, target):
    case = make_case(name, target, 7)
    kernel = build_decode_gemv(target=target, eager_wait=True) if name == "decode_gemv" else case.kernel
    runs, data = [], []
    for enabled in [False, True]:
        compiled = compile(kernel, schedule=enabled)
        out = case.output()
        compiled.emulate(grid=case.grid, args=(*case.inputs, out, *case.scalars))
        data.append(out)
        waits, overlap, pending = [], 0, 0
        queue = "vmcnt" if name == "decode_gemv" else "lgkmcnt"
        for line in compiled.asm.splitlines():
            code = line.partition("//")[0].strip()
            if match := re.match(rf"s_waitcnt {queue}\((\d+)\)", code):
                pending = int(match[1])
                waits.append(pending)
            if code.startswith(("v_mfma_", "v_mul_f32")) and pending:
                overlap += 1
        runs.append(dict(schedule=enabled, waits=waits, compute_after_partial_wait=overlap,
                         registers=[compiled.manifest[k] for k in ("vgprs", "sgprs", "agprs")],
                         validator=validate_compiled_regalloc(compiled)["status"],
                         numpy=compare(out, case.expected)))
    return dict(kernel=name, target=target, runs=runs,
                exact=np.array_equal(data[0].view(np.uint32), data[1].view(np.uint32)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    results = [measure(k, t) for k in ("gemm_v2", "decode_gemv") for t in ("gfx942", "gfx950")]
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps(results, indent=2))
    raise SystemExit(int(not all(r["exact"] and all(v["validator"] == "CHECKED" and v["numpy"]["passed"]
                                                    for v in r["runs"]) for r in results)))
