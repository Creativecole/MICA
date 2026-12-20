# MICA

**Machine Instruction Compiler & Analyzer for AMD CDNA GPUs**

MICA is an instruction-level Python DSL and Rust toolchain for AMD CDNA GPUs: deterministic compilation to ELF64, formal layout/address/regalloc verification, Wave64 CPU emulation, and equivalence-checked binary rewriting.

Targets: **gfx942** (CDNA 3 / MI300X) and **gfx950** (CDNA 4 / MI350X); both CPU-verified, awaiting hardware runs.

## Install

```sh
uv sync --locked --extra dev
uv run maturin develop --release
```

Requires Rust 1.86+, Python 3.12+, and [uv](https://docs.astral.sh/uv/). Optional tools: LLVM 22 (`llvm-mc`, `llvm-objdump`, `ld.lld`), Lean 4 and Z3 (`--extra verify`), and PyTorch (`--with torch`).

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

`compile` lowers waits, allocates registers, pads hazards, checks invariants, and emits a native `.co`. `emulate(..., check_async=True)` runs the emitted machine code on the CPU across two wave orders with deferred global stores.

The same code objects work from the CLI:

```sh
uv run mica vadd.co --strict
uv run mica optimize original.co -o optimized.co
uv run mica verify --equivalence original.co optimized.co --case vadd
```

See [kernels][kernels], [emulation][emulation], [binary rewriting][rewrite], and [formal verification][formal].

## Development

    cargo test --workspace --exclude mica-py
    uv run python -m tools.check_binding
    uv run pytest -ra

See [AGENTS.md][agents] for the repository map and invariants. Design notes live in [architecture][arch], [threat model][threat], [MI300X profiling][roofline], and [docs/][docs].

## License

Apache-2.0 ([LICENSE][license]). Decoder tables are generated from AMD's MIT-licensed [GPU ISA specifications](https://gpuopen.com/machine-readable-isa/); see [NOTICE][notice].

Inspired by [rumisle/thin](https://github.com/rumisle/thin).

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
