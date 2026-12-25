# MICA

**Machine Instruction Compiler & Analyzer for AMD CDNA GPUs.**

MICA is an instruction-level Python DSL and Rust toolchain targeting CDNA 3 (**gfx942** / MI300X)
and CDNA 4 (**gfx950** / MI350X): deterministic compilation to native ELF64 `.co`, independent
formal verification (Lean 4 / Z3 / `mica-verify`), Wave64 CPU emulation, and equivalence-checked
binary rewriting.

> Both `gfx942` and `gfx950` targets are CPU-verified (including LLVM 22 differential tests);
> physical silicon benchmarks remain `NOT_RUN` until executed on hardware.

| Layer | What it provides | Reference |
| --- | --- | --- |
| **Compiler & DSL** | Exact-order Python DSL, CFG `s_waitcnt` lowering, aligned `v`/`s`/`a` regalloc, CDNA hazard padding, native ELF64 emitter | [Architecture][arch] · [Kernels][kernels] |
| **Formal Verification** | Lean 4 layout/swizzle/regalloc proofs, Z3 BitVec address safety, independent `mica-verify` TCB (zero dep on `mica-passes`) | [Verification][formal] · [Threat Model][threat] |
| **Wave64 Emulator** | Pure-Rust CPU interpreter, `check_async` dual-wave-order replay, dynamic hazards, MFMA/MX models, structured traces | [Emulation][emulation] |
| **Binary Rewriter** | Alias-aware DAG scheduler, wait/NOP compaction, independent CFG+DAG equivalence verifier (`equiv.rs`) | [Binary Rewrite][rewrite] · [MI300X Guide][roofline] |

## Install

```sh
uv sync --locked --extra dev
uv run maturin develop --release
```

Requires Rust 1.86+, Python 3.12+, and [uv](https://docs.astral.sh/uv/) (zero mandatory third-party
Python runtime dependencies). Optional extras: LLVM 22 (`llvm-mc`, `llvm-objdump`, `ld.lld`),
Lean 4 + Z3 (`--extra verify`), and PyTorch (`--with torch`).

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

Repository map and invariants live in [AGENTS.md][agents]; structural laws, file-size ratchets, and
executable doc tests are enforced automatically in `tests/test_architecture.py` and
`tests/test_docs.py`. Full documentation is in [docs/][docs].

## Acknowledgments

Inspired by [rumisle/thin](https://github.com/rumisle/thin).

## License

Apache License 2.0 ([LICENSE][license]); third-party attributions in [NOTICE][notice].

[license]: LICENSE
[notice]: NOTICE
[agents]: AGENTS.md
[docs]: docs
[arch]: docs/ARCHITECTURE.md
[kernels]: docs/KERNELS.md
[emulation]: docs/EMULATION.md
[rewrite]: docs/BINARY_REWRITE.md
[formal]: docs/FORMAL_VERIFICATION.md
[threat]: docs/VERIFICATION_THREAT_MODEL.md
[roofline]: docs/ROOFLINE_GUIDE.md
