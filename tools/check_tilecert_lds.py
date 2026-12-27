"""Compare MICA with TileCert's compiled Lean oracle and check counter provenance."""

import argparse
import json
import random
import runpy
import subprocess
from pathlib import Path

from mica import analyze_lds_instruction

REV = "6dfdb31d568b67de2cd09431b9422f47329ce31d"
FIXTURE = Path(__file__).resolve().parents[1] / "tests/data/tilecert_lds.json"
ARCH = {"gfx942": "cdna3", "gfx950": "cdna4"}


def capture_data(repo):
    """Only run against a trusted checkout. Import addresses, never stored predictions."""
    root = repo / "tests/gpu_validation"
    build_specs = runpy.run_path(str(root / "amd_rocprof_concordance.py"))["build_model_specs"]
    specs = {sp["name"]: sp for sp in build_specs() if sp["kind"].startswith("lds")}
    records = {}
    for file in ("mi300x.json", "mi350x.json", "mi350x_gfx950.json"):
        capture = json.loads((root / "captures" / file).read_text())
        for row in capture["results"]:
            name = row["kernel"]
            if not name.startswith("lds_"):
                continue
            sp = specs[name]
            dual = sp["kind"] == "lds_dual"
            op = "ds_write" if sp["is_store"] else "ds_read"
            op += ("2_" if dual else "_") + sp["width"]
            if name == "lds_tr16_b64_cdna4_clean":
                op = "ds_read_b64_tr_b16"
            record = records.setdefault(name, dict(
                opcode=op, mask=sp["mask"], addresses=sp["addrs0" if dual else "addrs"],
                second=sp.get("addrs1"), counters={},
            ))
            value = row["hw_counters"]["SQ_LDS_BANK_CONFLICT"]
            if record["counters"].setdefault(capture["arch"], value) != value:
                raise ValueError(f"conflicting capture values for {name}")
    return dict(source=f"https://github.com/djsaunde/tilecert/tree/{REV}/tests/gpu_validation",
                counter="SQ_LDS_BANK_CONFLICT", records=records)


def instructions(samples):
    for record in json.loads(FIXTURE.read_text())["records"].values():
        for target in record["counters"]:
            yield target, record["opcode"], record["mask"], record["addresses"], record["second"]
    rng = random.Random(950)
    for target in ARCH:
        for kind in ("read", "write", "read2", "write2"):
            dual = kind.endswith("2")
            for bits in ((32, 64) if dual else (8, 16, 32, 64, 96, 128)):
                suffix = "u" if kind == "read" and bits < 32 else "b"
                step = bits // 8
                for i in range(samples):
                    mask = (1, 1 << 63, 65535, (1 << 64) - 1, rng.getrandbits(64))[i % 5]
                    if i == 0:
                        mask = 0
                    stride = rng.choice([0, 1, 2, 4, 8, 16, 32, 64])
                    a = [step * (rng.randrange(128) if i % 2 else lane * stride)
                         for lane in range(64)]
                    delta = step * rng.randrange(256)
                    b = [x + delta for x in a] if dual else None
                    yield target, f"ds_{kind}_{suffix}{bits}", mask, a, b


def query(case):
    target, op, mask, a, b = case
    width = "b" + op.split("_")[2][1:]
    fields = ["amd_lds_masked" if b is None else "amd_lds_dual_masked",
              ARCH[target], width, "store" if "write" in op else "load", str(mask)]
    return "\t".join(fields + [",".join(map(str, v)) for v in (a, b) if v is not None])


def predict(target, op, mask, a, b):
    def active(values):
        return [x if mask & (1 << i) else None for i, x in enumerate(values)]

    return analyze_lds_instruction(op, active(a), target=target,
                                   second_offsets=active(b) if b is not None else None)


def compare(cases, lines):
    for case, line in zip(cases, lines, strict=True):
        report = predict(*case)
        # Lean uses one as the reduction identity. MICA keeps zero for inactive phases.
        actual = (int(report.conflict_free), max(1, report.max_way_conflict), report.excess_cycles)
        if actual != tuple(map(int, line.split(","))):
            raise ValueError(f"MICA {actual}, TileCert {line} for {query(case)}")


def check_oracle(binary):
    cases = list(instructions(128))
    batch = "\n".join(map(query, cases)) + "\n"
    output = subprocess.run([binary, "batch"], input=batch, text=True, check=True,
                            stdout=subprocess.PIPE, timeout=180).stdout
    compare(cases, output.splitlines())
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="trusted TileCert checkout with tilecert-oracle built")
    parser.add_argument("--refresh", action="store_true", help="regenerate the pinned counter fixture")
    args = parser.parse_args()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip() != REV:
        parser.error(f"expected TileCert {REV}")
    data = capture_data(args.repo)
    if args.refresh:
        FIXTURE.write_text(json.dumps(data, indent=2) + "\n")
    if json.loads(FIXTURE.read_text()) != data:
        raise ValueError("counter fixture differs from upstream")
    count = check_oracle(args.repo / ".lake/build/bin/tilecert-oracle")
    print(f"{count} LDS requests matched TileCert {REV[:7]}")


if __name__ == "__main__":
    main()
