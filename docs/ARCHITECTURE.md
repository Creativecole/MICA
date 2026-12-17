# Architecture

`cdna-kit` separates authoring ergonomics (Python) from compiler semantics, verification, and binary decoding (Rust).

## Core Design Invariants

1. **Strict Language Boundary (`tools/check_binding.py`)**
   - `crates/cdna-py` performs only value serialization/conversion, error mapping, and PyO3 module registration.
   - `tools/check_binding.py` mechanically rejects loops (`for`/`while`/`loop`), comparison operators, domain `if` branches, functions > 40 lines, files > 400 lines, and unapproved crate dependencies inside `crates/cdna-py`.
2. **Immutable IR Snapshots**
   - Every analysis pass reads an immutable `cdna_ir::Snapshot` containing pre-validated labels, CFG predecessor/successor adjacency lists, and reachability. Transformations always produce a new `Program`.
3. **Zero Instruction Reordering & Explicit Refusal**
   - The compiler never reorders, fuses, or silently spills user instructions.
   - Register budget overflows, unsupported target instructions (`gfx950`-only ops on `gfx942`), cross-wavefront LDS races without `s_barrier`, or unrecognized binary encodings fail immediately with structured `Diag` records.
4. **Independent Verification & Negative Controls**
   - `cdna_passes::waitcnt::verify_asm_waits` parses rendered `.s` text from scratch with independent physical register FIFO tracking—it shares no state with `lower_waits`.
   - `tests/test_mutants.py` injects real-world CDNA bugs (off-by-one `vmcnt`/`lgkmcnt`, dropped `s_nop 0` after `m0`, unwaited LDS DMA before `s_barrier`, WAW dead load overwrite, 32-bit 4 GiB wraparound, round-toward-zero truncation) to guarantee every detector catches regressions.
5. **Table-Driven Official ISA Decoding & Round-Trip Law**
   - `tools/isagen.py` compiles AMD's official MIT-licensed `amdgpu_isa_cdna3.xml` (`gfx942`, 1,487 entries) and `amdgpu_isa_cdna4.xml` (`gfx950`, 1,586 entries) into embedded JSON decode tables in `crates/cdna-isa/data/`.
   - `cdna_isa::decode_stream_for_target` decodes all 20 CDNA encoding families natively in pure Rust, and every instruction emitted by `cdna_isa::encode_instruction` round-trips through the XML table decoder to identical bytes.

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
