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
5. **Table-driven ISA decoding and differential tests**
   - `tools/isagen.py` compiles AMD's official MIT-licensed `amdgpu_isa_cdna3.xml` (`gfx942`, 1,487 entries) and `amdgpu_isa_cdna4.xml` (`gfx950`, 1,586 entries) into embedded JSON decode tables in `crates/mica-isa/data/`.
   - The decoder covers more instructions than the encoder. LLVM tests compare the five example programs on both targets. They do not establish full ISA coverage or numerical correctness.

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
