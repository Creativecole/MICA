"""Compare compacted and original AITER binaries on the same CPU inputs."""
import argparse
import hashlib
import json
from pathlib import Path

from mica import compact_waits, roundtrip_co
from mica.emu import emulate_co
from tools.run_aiter_gemm import DEFAULT, run


def measure(cache, m, seed, download=False):
    file = DEFAULT.replace("_m1.co", f"_m{m}.co")
    from tools.run_aiter_kernels import _load_image
    image = _load_image(file, cache_dir=cache, download=download)
    optimized = compact_waits(image)

    def replay(_, **kwargs):
        return emulate_co(optimized, **kwargs)

    before = run(image, seed, file=file)
    after = run(image, seed, file=file, execute=replay)

    def stats(data, result):
        listing = roundtrip_co(data)
        return dict(sha256=hashlib.sha256(data).hexdigest(), instructions=listing.instructions,
                    waits=listing.assembly.count("s_waitcnt "), output=result["output_sha256"],
                    issued_waits=result["report"]["instructions"]["s_waitcnt"],
                    numpy=result["cpu_vs_numpy"])

    a, b = stats(image, before), stats(optimized, after)
    passed = (before["passed"] and after["passed"] and a["output"] == b["output"]
              and before["input_sha256"] == after["input_sha256"]
              and b["waits"] < a["waits"] and b["issued_waits"] < a["issued_waits"])
    return dict(file=file, seed=seed, before=a, after=b, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("target/aiter"))
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    rows = [measure(args.cache, m, 7) for m in (1, 2)]
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps(rows, indent=2))
    raise SystemExit(int(not all(row["passed"] for row in rows)))
