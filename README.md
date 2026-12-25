# MICA

**Machine Instruction Compiler & Analyzer for AMD CDNA GPUs.**

MICA is an instruction-level Python DSL and 100% safe Rust toolchain (`#![forbid(unsafe_code)]`,
minimal core dependencies, zero Python runtime dependencies) targeting AMD CDNA 3 (**gfx942** /
MI300X) and CDNA 4 (**gfx950** / MI350X).

> [!NOTE]
> Both `gfx942` and `gfx950` targets are CPU-verified (including LLVM 22 differential suites and a
> [100% static CDNA 3/4 ISA dispatch gate](tests/test_emu_tier_b.py)); physical silicon timings and
> hardware counters remain `NOT_RUN` until executed on MI300X/MI350X hardware.

| Layer | Capabilities & enforced guarantees | Reference |
| --- | --- | --- |
| **Compiler & DSL** | Exact-order Python DSL, CFG `s_waitcnt` lowering, aligned `v`/`s`/`a` regalloc, CDNA hazard padding, table-driven 20-family ELF64 emitter | [architecture][arch] · [kernels][kernels] |
| **Formal Verification** | Lean 4 layout/swizzle/regalloc proofs, Z3 BitVec address safety, independent `mica-verify` TCB (zero dep on `mica-passes`), [proof-policy gate](tools/check_proof_policy.py) | [formal-verification][formal] · [threat-model][threat] |
| **Wave64 Emulator** | Pure-Rust CPU interpreter, `check_async` dual-wave-order replay, dynamic hazards, MFMA/MX models, structured traces | [emulation][emulation] |
| **Binary Rewriter** | Alias/latency/LDS-bank-aware DAG scheduler, wait/NOP compaction, independent CFG+DAG equivalence verifier (`equiv.rs`) | [binary-rewrite][rewrite] · [roofline-guide][roofline] |

## Install

```sh
uv sync --locked --extra dev
uv run maturin develop --release
```

Requires Rust 1.86+, Python 3.12+, and [uv](https://docs.astral.sh/uv/). Optional extras: LLVM 22
(`llvm-mc`, `llvm-objdump`, `ld.lld`), Lean 4 + Z3 (`--extra verify`), and PyTorch (`--with torch`).

## Example

```python
import numpy as np
from mica import Args, KernelDef, O, cdiv, compile


def body(b):
    x, y, z, n = b.load_args()
    n_bytes = n << 2
    rx = b.make_buffer_rsrc("rx", x, n_bytes)
    ry = b.make_buffer_rsrc("ry", y, n_bytes)
    rz = b.make_buffer_rsrc("rz", z, n_bytes)
    i = (b.wgid_x * 256) + b.tid_x
    with b.lanes(i < n, skip_if_empty=True):
        off = i << 2
        a, c = b.V.f32(), b.V.f32()
        b.emit(O.buffer_load(a, off, rx))
        b.emit(O.buffer_load(c, off, ry))
        b.wait(a, c)
        a += c
        b.emit(O.buffer_store(a, off, rz))
        b.wait_queue("vmcnt", 0)
    b.endpgm()


n = 257
x, y = np.random.default_rng(0).standard_normal((2, n)).astype(np.float32)
z = np.zeros(n, np.float32)
vadd = KernelDef("vadd_f32", Args(x="ptr", y="ptr", z="ptr", n="u32"), body, wgsize=256)
kernel = compile(vadd)
kernel.emulate(grid=(cdiv(n, 256), 1, 1), args=(x, y, z, n), check_async=True)
assert np.array_equal(z, x + y)
```

`compile` lowers waits, allocates registers, pads hazards, audits invariants, and emits a native
`.co` (`kernel.save_co("vadd.co")`). `emulate(..., check_async=True)` executes the emitted machine
code on CPU across two opposite wave orders with deferred global stores.

The same `.co` binary works directly from the CLI:

```sh
uv run mica vadd.co --strict
uv run mica optimize vadd.co -o vadd_opt.co
uv run mica verify --equivalence vadd.co vadd_opt.co --case vadd
```

## Development

```sh
cargo test --workspace --exclude mica-py
uv run python -m tools.check_binding
uv run pytest -ra
```

Lasting invariants live in [AGENTS.md][agents]; architectural laws (crate DAG, external-dep
allowlist, zero `unsafe`, file-size ratchets) and executable doc tests live in
[test_architecture.py](tests/test_architecture.py) and [test_docs.py](tests/test_docs.py). Full
documentation is indexed in [docs/][docs].

## Acknowledgments

Inspired by [rumisle/thin](https://github.com/rumisle/thin).

## License

Apache License 2.0 ([LICENSE][license]); third-party attributions in [NOTICE][notice].

[license]: LICENSE
[notice]: NOTICE
[agents]: AGENTS.md
[docs]: docs
[arch]: docs/architecture.md
[kernels]: docs/kernels.md
[emulation]: docs/emulation.md
[rewrite]: docs/binary-rewrite.md
[formal]: docs/formal-verification.md
[threat]: docs/verification-threat-model.md
[roofline]: docs/roofline-guide.md
