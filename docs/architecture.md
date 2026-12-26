# Architecture

The Python DSL emits a JSON program. Rust compiles it and can audit, run or
rewrite the resulting code object. The Python address verifier reads the
compiled physical IR directly.

```text
KernelDef -> Program -> Snapshot -> waits -> allocation -> verify_regalloc -> hazards -> audit
   -> AMDHSA assembly -> wait verification -> native ELF64 or LLVM 22/24
```

## Compilation

[The pipeline](../crates/mica-codegen/src/pipeline.rs) builds an immutable
`Snapshot` with validated labels, control-flow edges and reachability. A pass
that changes a program returns a new one. The next analysis gets a fresh
snapshot, so it cannot reuse stale edges or register assignments.

The default path preserves instruction order. With `compile(..., schedule=True)`,
MICA compiles the original first. It accepts a scheduled candidate only if
compilation succeeds and neither the allocation nor peak live dwords increase
in any register file. Register exhaustion produces a diagnostic. There is no
implicit spilling.

The wait pass tracks outstanding producers through branches and backedges.
For each producer a join keeps the smallest count of younger ordered operations
on the incoming paths. Scalar memory consumers require a zero wait. Static LDS
race checking compares physical byte ranges (`abs_range`) across regions, so
overlapping `lds_union` arms require an intervening `s_barrier` while disjoint
`lds_struct` sub-ranges do not. After allocation, hazard padding inserts
required wait states. The assembly verifier parses the rendered text and checks
physical-register dependencies again.

## Boundaries

| Component | Responsibility |
| --- | --- |
| [PyO3 bindings](../crates/mica-py/src) | Convert values, map errors and register exports. The [binding checker](../tools/binding-check/src/main.rs) checks syntax before macro expansion. Review custom macro bodies separately. |
| [ISA tables](../crates/mica-isa/src/table.rs) | Share target-specific AMD operand and encoding data between encoder and decoder, with canonical mnemonic facts in [`facts.rs`](../crates/mica-isa/src/facts.rs). LLVM 22 and 24 supply a second encoding and disassembly path in tests. |
| [Formal checks](formal-verification.md) | Check layout theorems, physical-IR address bounds and allocation witnesses. The Rust allocation validator has no dependency on the optimizer. |
| [Binary rewrite](binary-rewrite.md) | Decode existing images, transform eligible kernels and verify the emitted bytes. Scheduling here has separate eligibility and equivalence checks. |
| [Wave64 emulation](emulation.md) | Execute concrete inputs on the CPU. Replay can expose order-dependent results. Hardware timings and GPU correctness require a device run. |

## Checking changes

Use the [build and test commands](../AGENTS.md#build-and-test).
[Architecture tests](../tests/test_architecture.py) check crate dependencies,
Rust safety rules, Python imports, [file budgets and compile SLOs](../tests/budgets.toml)
(strict local check via `MICA_STRICT_SLO=1` or `python -m tools.bench_compile --check`).
[Documentation tests](../tests/test_docs.py) run examples and check the link
graph and kernel inventory. [Mutation tests](../tests/test_mutants.py) cover
missed waits, missing hazard padding, address wraparound and truncation.
