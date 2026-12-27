# MICA

**Machine Instruction Compiler & Analyzer** for AMD CDNA GPUs.

MICA compiles an instruction-level Python DSL to AMDGPU ELF code objects, runs
emitted machine code on a Wave64 CPU emulator, and audits or rewrites binaries.
The Rust backend lowers waits, assigns registers, and pads hardware hazards while
preserving your instruction order by default.

Targets are CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`). CPU and LLVM checks cover
both targets. Correctness and performance on physical GPUs remain unverified.

## Install

From a checkout with Python 3.12+, Rust 1.86+ and [uv][uv] installed, run

```sh
uv sync --locked --extra dev
uv run --no-sync maturin develop --locked --release
```

The example uses NumPy from the development environment. The native emitter
and Wave64 emulator run without ROCm or LLVM. On ROCm, `HipModule.from_compiled(kernel)`
loads native code by default. Pass `native=False` to use [LLVM](docs/kernels.md#select-an-llvm-toolchain).

## Example

Save this as `vadd.py` and run `uv run --no-sync python vadd.py`. The last
workgroup has one active lane, so the example exercises the tail mask.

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
kernel.save_co("vadd.co")
```

The example checks the output after two wave orders agree. To audit the saved
image, schedule a copy and replay a second input against NumPy, run

```sh
uv run --no-sync mica vadd.co --strict
uv run --no-sync mica optimize vadd.co -o vadd_opt.co
uv run --no-sync mica verify --equivalence vadd.co vadd_opt.co --case vadd
```

`optimize` requires a new output path. Without `--case`, the last command
runs [static equivalence checks][rewrite] only. Each rewrite report distinguishes
those checks from CPU replay, the reference comparison and GPU execution.

## Development

[AGENTS.md][agents] lists the build commands, test suites and crate boundaries.
The [documentation][docs] covers kernel contracts, [CPU execution][emu],
[formal verification][formal] and hardware measurement instructions.

## Acknowledgments

Inspired by [rumisle/thin](https://github.com/rumisle/thin).

## License

MICA uses the [Apache License 2.0][license]. See [NOTICE][notice] for third-party credits.

[uv]: https://docs.astral.sh/uv/
[agents]: AGENTS.md
[docs]: docs/README.md
[emu]: docs/emulation.md
[rewrite]: docs/binary-rewrite.md
[formal]: docs/formal-verification.md
[license]: LICENSE
[notice]: NOTICE
