# MICA Documentation

Start with the [vector addition example](../README.md#example) to produce a
`.co` file. Use the kernel guide for launch constraints and the emulator guide
to inspect individual lanes. The rewrite guide explains which evidence each
command produces.

| Document | Scope |
| --- | --- |
| [architecture.md](architecture.md) | Core compiler invariants, compilation pipeline, crate layering, and executable rules. |
| [kernels.md](kernels.md) | Native compilation, all 13 CDNA kernels (GEMM v1–v5, attention, LLM ops), roundtrip/audit CLI, PyTorch/hipBLASLt harnesses, and ROCm GPU tests. |
| [emulation.md](emulation.md) | Wave64 execution, reverse and seeded replay, arithmetic limits, tracing and AITER regressions. |
| [binary-rewrite.md](binary-rewrite.md) | Safe input layouts, cross-block motion, independent checks and reproducible CPU evaluations. |
| [formal-verification.md](formal-verification.md) | Assurance taxonomy, Lean 4 / Z3 / `mica-verify` specifications, proof obligations, and proof-carrying certificates. |
| [verification-threat-model.md](verification-threat-model.md) | Threat model, Trusted Computing Base (TCB), untrusted passes, and protected verification surface. |
| [roofline-guide.md](roofline-guide.md) | MI300X preflight, validation, fair timing protocol, `rocprofv3` counters, and roofline inputs. |

For repository layout and contributor invariants, see [AGENTS.md](../AGENTS.md).
