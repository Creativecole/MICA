# Architecture

`mica` separates authoring ergonomics (Python) from compiler semantics, verification, and binary decoding (Rust).

## Core Design Invariants

1. **Strict Language Boundary (`tools/check_binding.py`)**
   - `crates/mica-py` performs only value serialization/conversion, error mapping, and PyO3 module registration.
   - The Python launcher runs [the Rust checker](../tools/binding-check/src/main.rs). Cargo metadata identifies normal dependencies and workspace paths. Metadata errors stop the check.
   - A `syn` visitor checks flat module layout, Python export attributes, loops, comparisons and ordinary `if` expressions. It permits destructuring via `if let` or `match`. Limits are 40 lines per function or method and 400 per file. Diagnostics include a source line and column. Expression lists inside macros are checked when parseable. Custom macro grammars and expanded code still require review.
2. **Immutable IR Snapshots**
   - Every analysis pass reads an immutable `mica_ir::Snapshot` containing pre-validated labels, CFG predecessor/successor adjacency lists, and reachability. Transformations always produce a new `Program`.
3. **Zero Instruction Reordering & Explicit Refusal**
   - The compiler never reorders, fuses, or silently spills user instructions.
   - Register budget overflows, unsupported target instructions (`gfx950`-only ops on `gfx942`), cross-wavefront LDS races without `s_barrier`, and other detected violations produce structured diagnostics. Failed binary decoding sets `decoded_ok=false`.
4. **Independent Verification & Negative Controls**
   - `mica_passes::waitcnt::verify_asm_waits` parses rendered `.s` text from scratch with independent physical register tracking. At a merge each producer keeps its minimum count of younger ordered operations across incoming paths. Scalar memory operations require a zero wait before use. Hazard padding follows control-flow edges, including loop backedges.
   - `tests/test_mutants.py` injects real-world CDNA bugs (off-by-one `vmcnt`/`lgkmcnt`, dropped `s_nop 0` after `m0`, unwaited LDS DMA before `s_barrier`, WAW dead load overwrite, 32-bit 4 GiB wraparound, round-toward-zero truncation) as regression cases.
5. **Table-driven ISA codec and differential tests**
   - `tools/isagen.py` compiles AMD's official MIT-licensed `amdgpu_isa_cdna3.xml` (`gfx942`, 1,487 entries) and `amdgpu_isa_cdna4.xml` (`gfx950`, 1,586 entries) into embedded JSON tables in `crates/mica-isa/data/`, loaded once via `crates/mica-isa/src/table.rs` and shared symmetrically by `table_decoder/` and `table_encoder/` across all 20 CDNA encoding families.
   - LLVM 22 differential suites (`tests/test_code_objects.py`, `tests/test_emu_tier_a.py`, `tests/test_emu_tier_b.py`) cross-check encodings, round-trips, and execution semantics on both targets; they do not substitute for physical silicon validation.
6. **Wave64 CPU Emulation & Binary Rewriting (`crates/mica-emu`, `crates/mica-passes/src/rewrite/`)**
   - `crates/mica-emu` executes decoded CDNA 3/4 ELF64 code objects on CPU with strict `vmcnt`/`lgkmcnt` tracking, deferred stores and dual-wave-order replay (`check_async=True`), dynamic hazard auditing, FP32 rounding/denormal descriptor modes, grouped MFMA/MX models, 100% static CDNA 3/4 ISA dispatch coverage, and structured traces.
   - `crates/mica-passes/src/rewrite/` provides an explicit/implicit register dependency model (`SCC`/`VCC`/`EXEC`/`M0`), sound alias-aware memory analysis (`Kernarg`/`Global`/`Lds`/`Scratch` plus intra-block offset intervals and power-of-2 XOR-swizzled high-region separation), CDNA 3/4 latency profiles (`latency.rs`), static Wave64 LDS bank-conflict analysis (`lds.rs`), CFG backward liveness register pressure/occupancy estimation, static stall-cycle proxy metrics, `s_clause`-respecting pressure-guarded DAG list scheduling, hazard-slot filling, cross-basic-block wait motion, wait relaxation, incremental local-window `s_nop` removal/shrinking, and an independent CFG+DAG rewrite equivalence verifier (`equiv.rs`).
   - Exposed via `mica optimize`, `mica verify --equivalence`, and `mica benchmark`. See [emulation.md](emulation.md) and [binary-rewrite.md](binary-rewrite.md).
7. **Executable Architectural & Documentation Laws (`tests/test_architecture.py`, `tests/test_docs.py`, `tests/budgets.toml`)**
   - Structural invariants are enforced as CI tests rather than prose: exact 8-crate dependency DAG, minimal third-party dependency allowlist, `unsafe_code = "forbid"`, banned library stub/stdio macros, Rust 2018+ `mod.rs`-free layout, target-agnostic `mica-ir`, zero runtime Python dependencies, cold import speed/purity, and shrink-only file-size ratchets.
   - `tests/test_docs.py` verifies relative markdown links (including `#anchor` slugs and reference links), `AGENTS.md` Layout/Docs paths, lowercase kebab-case doc filenames, bidirectional kernel/doc inventory, doc hygiene, and executes live Python examples in `README.md`, `docs/emulation.md`, and `docs/kernels.md`.

## Compilation Pipeline

```text
Python KernelDef (dsl.py + layout.py)
   │  JSON Program IR
   ▼
1. Snapshot::build          ── Validate labels, branches, reachability
2. lower_waits              ── CFG forward fixpoint lowering WaitTarget -> s_waitcnt
3. allocate_registers       ── CFG interference graph + aligned v/s/a coloring + peak pressure
4. insert_hazards           ── CDNA Sec. 4.5 manual wait-state s_nop padding (no reordering)
5. audit_program + residency── Target check, LDS epoch race check, 4GiB & truncation lints, occupancy
6. render_amdhsa_asm        ── Render AMDHSA .s + .amdhsa_kernel + .amdgpu_metadata v1.2
7. verify_asm_waits         ── Independent assembly wait verifier over final .s output
   │
   ▼
emit_code_object (native ELF64 .co)  OR  assemble_external (clang/llvm-mc + ld.lld)
```
