# MICA

AMDGPU compiler, static/formal verifier, Wave64 CPU emulator, and binary rewriter targeting CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`). Compilation, formal verification, CPU emulation, and binary rewriting run without a GPU.

MI300X preflight passes on CPU (`hardware=NOT_RUN`). Real GPU correctness, numerical accuracy on hardware, and timing/stall reductions remain unverified until MI300X measurement.

## Requirements

- Rust 1.86+, Python 3.12+, and [uv](https://docs.astral.sh/uv/)
- Optional: LLVM 22 (`llvm-mc`, `llvm-objdump`, `ld.lld`), Lean 4 + Z3 (`--extra verify`), PyTorch (`--with torch`), and ROCm MI300X (`rocprofv3`)

## Quickstart

```sh
uv sync --locked --extra dev
uv run maturin develop --release
uv run python -c "from mica import compile; from kernels.vadd import build_vadd; compile(build_vadd()).save_co('vadd.co')"
uv run mica vadd.co --strict
```

The last line reports `vadd_f32` on `Gfx942` with status `PASS` under MICA's static rules. It does not execute on a GPU.

Run the emitted code object on the CPU Wave64 interpreter:

```python
from array import array
from kernels.vadd import build_vadd, vadd_grid
from mica import compile

n = 257
x, y, z = array("f", range(n)), array("f", [2]) * n, array("f", [0]) * n
report = compile(build_vadd(target="gfx942")).emulate(grid=vadd_grid(n), args=(x, y, z, n))
assert z == array("f", range(2, n + 2)) and report["waves"] == 8
```

## CLI

```sh
uv run mica path/to/kernel.co --strict
uv run mica disasm vadd.co -o vadd.disasm.s
uv run mica reencode vadd.disasm.s -o vadd.text.bin
uv run mica roundtrip vadd.co --json -o vadd.rebuilt.co
uv run mica optimize original.co -o optimized.co
uv run mica verify --equivalence original.co optimized.co --case vadd
uv run mica benchmark original.co optimized.co --case gemm_v2 [--gpu]
uv run mica verify --all --json -o formal/artifacts/full_report.json
```

## Documentation

| Doc | What |
| --- | --- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Core compiler invariants, compilation pipeline, and module boundaries. |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Five native kernels (`vadd`, `gemm_v1..v3`, `decode_gemv`), roundtrip/audit CLI, optional PyTorch op, and ROCm GPU tests. |
| [`docs/EMULATION.md`](docs/EMULATION.md) | Wave64 CPU emulator, `check_async` replay, MFMA/MX models, tracing, 80/80 AITER `.text` round trip, and 27-binary regressions. |
| [`docs/BINARY_REWRITE.md`](docs/BINARY_REWRITE.md) | Alias-aware DAG scheduler, wait/hazard-slot/NOP passes, equivalence verifier, 32-kernel fuzz suite, and 47/47 eval results. |
| [`docs/FORMAL_VERIFICATION.md`](docs/FORMAL_VERIFICATION.md) | Lean 4 layout/swizzle proofs (48 kernel-audited theorems), Z3 BitVec address checks, and `mica-verify` regalloc validation. |
| [`docs/VERIFICATION_THREAT_MODEL.md`](docs/VERIFICATION_THREAT_MODEL.md) | Threat model, trusted computing base, untrusted passes, and protected verification surface. |
| [`docs/ROOFLINE_GUIDE.md`](docs/ROOFLINE_GUIDE.md) | MI300X preflight (`23 native, 14 AITER, hardware=NOT_RUN`), validation, timing protocol, and `rocprofv3` counters. |

## Development

See [AGENTS.md](AGENTS.md).

```sh
cargo fmt --all -- --check
cargo clippy --workspace --exclude mica-py --all-targets -- -D warnings
cargo test --workspace --exclude mica-py
uv run python -m tools.check_binding
uv run pytest -ra
```

## License

Apache-2.0 ([LICENSE](LICENSE)). Decoder tables are generated from AMD's MIT-licensed [GPU ISA specifications](https://gpuopen.com/machine-readable-isa/); see [NOTICE](NOTICE).

Inspired by [rumisle/thin](https://github.com/rumisle/thin).
