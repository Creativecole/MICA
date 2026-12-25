# MICA Documentation

Reference guides for MICA's compiler, formal verification infrastructure, Wave64 CPU emulator,
binary rewriter, and MI300X profiling workflow.

| Document | Scope |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core compiler invariants, compilation pipeline, crate layering, and executable rules. |
| [KERNELS.md](KERNELS.md) | Native compilation, all 13 CDNA kernels (GEMM v1–v5, attention, LLM ops), roundtrip/audit CLI, PyTorch/hipBLASLt harnesses, and ROCm GPU tests. |
| [EMULATION.md](EMULATION.md) | Wave64 CPU execution model, `check_async` dual-schedule replay, arithmetic models, Tier A/B & 100% static ISA coverage, tracing, and AITER regressions. |
| [BINARY_REWRITE.md](BINARY_REWRITE.md) | Binary rewrite pipeline, alias/latency/LDS-bank/DAG/NOP passes, `equiv.rs` equivalence verifier, fuzzing, and 47-run evaluation numbers. |
| [FORMAL_VERIFICATION.md](FORMAL_VERIFICATION.md) | Assurance taxonomy, Lean 4 / Z3 / `mica-verify` specifications, proof obligations, and proof-carrying certificates. |
| [VERIFICATION_THREAT_MODEL.md](VERIFICATION_THREAT_MODEL.md) | Threat model, Trusted Computing Base (TCB), untrusted passes, and protected verification surface. |
| [ROOFLINE_GUIDE.md](ROOFLINE_GUIDE.md) | MI300X preflight, validation, fair timing protocol, `rocprofv3` counters, and roofline inputs. |

For repository layout and contributor invariants, see [AGENTS.md](../AGENTS.md).
