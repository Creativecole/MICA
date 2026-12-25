# MICA Documentation

Reference guides for MICA's compiler, formal verification infrastructure, Wave64 CPU emulator,
binary rewriter, and MI300X profiling workflow.

| Document | Scope |
| --- | --- |
| [architecture.md](architecture.md) | Core compiler invariants, compilation pipeline, crate layering, and executable rules. |
| [kernels.md](kernels.md) | Native compilation, all 13 CDNA kernels (GEMM v1–v5, attention, LLM ops), roundtrip/audit CLI, PyTorch/hipBLASLt harnesses, and ROCm GPU tests. |
| [emulation.md](emulation.md) | Wave64 CPU execution model, `check_async` dual-schedule replay, arithmetic models, Tier A/B & 100% static ISA coverage, tracing, and AITER regressions. |
| [binary-rewrite.md](binary-rewrite.md) | Binary rewrite pipeline, alias/latency/LDS-bank/DAG/NOP passes, `equiv.rs` equivalence verifier, fuzzing, and 47-run evaluation numbers. |
| [formal-verification.md](formal-verification.md) | Assurance taxonomy, Lean 4 / Z3 / `mica-verify` specifications, proof obligations, and proof-carrying certificates. |
| [verification-threat-model.md](verification-threat-model.md) | Threat model, Trusted Computing Base (TCB), untrusted passes, and protected verification surface. |
| [roofline-guide.md](roofline-guide.md) | MI300X preflight, validation, fair timing protocol, `rocprofv3` counters, and roofline inputs. |

For repository layout and contributor invariants, see [AGENTS.md](../AGENTS.md).
