"""Run the pinned AITER A16W8 GEMM code object without ROCm."""
import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from mica import roundtrip_co
from mica.emu import TraceConfig, bf16_bits, emulate_co, fp8_bits

MANIFEST = json.loads(Path(__file__).with_name("aiter_samples.json").read_text())
BASE = f"https://raw.githubusercontent.com/ROCm/aiter/{MANIFEST['revision']}/"


@dataclass(frozen=True)
class Gemm:
    m: int
    n: int
    k: int
    columns: int

    @property
    def waves(self) -> int:
        return self.k // 1024

    @property
    def symbol(self) -> str:
        return f"_ZN5aiter33a16w8gemm_bf16_fp8_n{self.n}_k{self.k}_m{self.m}E"


def gemm_cases() -> dict[str, Gemm]:
    cases = {}
    for file in MANIFEST["files"]:
        match = re.fullmatch(r"hsa/gfx950/a16w8gemm/a16w8gemm_bf16_fp8_n(\d+)_k(\d+)_m(\d+)\.co", file)
        if match:
            n, k, m = map(int, match.groups())
            # Columns per workgroup from the launch geometry of these pinned binaries.
            columns = 4 if k == 2048 else (6 if m == 8 else 9)
            cases[file] = Gemm(m, n, k, columns)
    return cases


CASES = gemm_cases()
DEFAULT = "hsa/gfx950/a16w8gemm/a16w8gemm_bf16_fp8_n8192_k2048_m1.co"


def inputs(seed: int, case: Gemm):
    # Every partial sum fits in 24 significant bits for K <= 8192.
    rng = np.random.default_rng(seed)
    x = rng.integers(-127, 128, (case.m, case.k), dtype=np.int16).astype(np.float32) / 64
    indices = rng.integers(0, 31, (case.n, case.k), dtype=np.uint8)
    levels = np.arange(-15, 16, dtype=np.float32) / 8
    scale = rng.integers(1, 32, case.n).astype(np.float32) / 16
    expected = ((x @ levels[indices].T) * scale).ravel()
    # Independent BF16 reference via the discarded fraction and retained LSB.
    bits = expected.view(np.uint32)
    high, low = bits >> 16, bits & 65535
    up = (low > 32768) | ((low == 32768) & (high % 2 == 1))
    return (bf16_bits(x), fp8_bits(levels, "gfx950")[indices], scale), (high + up).astype(np.uint16)


def run(image: bytes, seed: int, wave: int = 0, lane: int = 0, *, file: str = DEFAULT, execute=emulate_co) -> dict:
    case = CASES[file]
    digest = hashlib.sha256(image).hexdigest()
    if digest != MANIFEST["files"][file]:
        raise ValueError("AITER code object SHA-256 mismatch")
    listing = roundtrip_co(image)
    args, expected = inputs(seed, case)
    before = [hashlib.sha256(a).hexdigest() for a in args]
    count = expected.size
    out = np.full(count + 64, 0x7FC1, dtype=np.uint16)
    grid = (case.n // case.columns, 1, 1)
    report = execute(image, symbol=case.symbol, grid=grid, args=(*args, out),
                        trace=TraceConfig(wave=wave, lane=lane))
    mismatch = np.flatnonzero(out[:count] != expected)
    guard = bool(np.all(out[count:] == 0x7FC1))
    unchanged = before == [hashlib.sha256(a).hexdigest() for a in args]
    events = report["trace"]["events"]
    writes = [e for e in events if e["instruction"].startswith("ds_write_b32 ")]
    stores = [e for e in events if e["instruction"].startswith("global_store_short ")]
    masks_ok = (len(writes) == case.columns * case.m and all(int(e["exec"], 16) == 1 << 63 for e in writes)
                and [int(e["exec"], 16) for e in stores] == ([(1 << len(writes)) - 1] if wave == 0 else [])
                and events[-1]["exec"] == "0xffffffffffffffff")
    passed = (masks_ok and not mismatch.size and guard and unchanged and report["stores"] == count
              and report["waves"] == grid[0] * case.waves and report["barriers"] == case.n // case.columns)
    verdict = dict(elements=count, mismatches=int(mismatch.size), guard_ok=guard, inputs_unchanged=unchanged)
    if mismatch.size:
        i = int(mismatch[0])
        verdict["first"] = dict(index=i, actual_bits=int(out[i]), expected_bits=int(expected[i]))
    return dict(kernel=f"AITER A16W8 M{case.m} N{case.n} K{case.k}", target="gfx950", symbol=case.symbol, grid=grid,
                source=BASE + file, co_sha256=digest, instructions=listing.instructions, seed=seed,
                masks_ok=masks_ok, input_sha256=before, output_sha256=hashlib.sha256(out[:count]).hexdigest(),
                cpu_vs_numpy=verdict, hardware={"status": "NOT_RUN"}, report=report, passed=passed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--co", type=Path)
    source.add_argument("--download", action="store_true", help="Fetch the pinned image into memory")
    parser.add_argument("--file", choices=CASES, default=DEFAULT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wave", type=int, default=0)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.download:
        with urlopen(BASE + args.file, timeout=30) as response:
            image = response.read()
    else:
        image = args.co.read_bytes()
    result = run(image, args.seed, args.wave, args.lane, file=args.file)
    args.output.write_text(json.dumps(dict(passed=result["passed"], results=[result]), indent=2))
    print(dict(passed=result["passed"], masks_ok=result["masks_ok"], **result["cpu_vs_numpy"]))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
