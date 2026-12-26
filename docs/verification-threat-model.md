# Verification threat model

A proof covers the property and input domain in its certificate. The main
review risks are a wrong model, a smaller domain than callers expect and a
checker that repeats the implementation's mistake. A stale report can also
make an earlier success look current.

## Trust boundaries

| Component | What a passing check assumes |
| --- | --- |
| Lean 4 | The pinned kernel checks the theorem terms. [SpecLock](../formal/lean/Mica/SpecLock.lean) fixes required theorem types and core definitions. [AuditAxioms](../formal/lean/Mica/AuditAxioms.lean) permits only `propext`, `Classical.choice` and `Quot.sound`. Review the locked statements themselves. |
| Z3 and the [address model](../python/mica/address/) | The launch predicates describe valid callers. Instruction effects, branch masks and loop summaries match the compiled IR. A proof requires satisfiable preconditions and no counterexample. |
| [Register validator](../crates/mica-verify/src/regalloc.rs) | Independent liveness, range and rewrite checks implement the allocation contract. The validator shares IR and ISA definitions with the allocator. Lean covers mathematical properties of the model. |
| [Binary verifier](../crates/mica-passes/src/rewrite/equiv.rs) | The verifier derives dependencies separately from the scheduler. Both rely on the ISA metadata, decoder and register conventions. Wait and hazard checks are also required. |
| [Artifact binding](../python/mica/verify_artifact.py) | The checked-out sources and toolchain are trusted. Digests identify the inputs and verifier. A matching digest alone supplies no proof of the result. |

The compiler, allocator and rewrite passes supply candidates. Review changes
to the checkers independently of the candidates they accept. Reproduce the
[proofs and negative cases](formal-verification.md#reproduction) when changing
a contract, semantics rule or translation between representations.

## Protected verification surface

**A human maintainer must review changes to protected paths before merge.**
The [coverage manifest](../formal/specs/coverage_manifest.json) is the single
list used by the certificate builder and the review check. Its `protected_paths`
object maps repository-relative paths to roles.

| Role | Effect |
| --- | --- |
| `spec` | Bind each file, including the manifest itself, into `spec_sha256`. |
| `verifier` | Bind each file into `verifier_sha256`. A missing bound file stops verification. |
| `review` | Flag changes to a file or directory prefix for review. Directory entries cover future additions. They do not hash the contents recursively. |

Register new checker files explicitly. The [surface tests](../tests/test_formal_surface.py)
compare the manifest with the source tree and verification registries.
Changes to a bound source require fresh certificates. The [policy checker](../tools/check_proof_policy.py)
reports protected changes in the committed diff against the base branch.

```sh
uv run --no-sync python -m tools.check_proof_policy --diff-base origin/main
uv run --no-sync pytest tests/test_formal_surface.py -q
```

For a review, compare launch domains and obligation counts with the baseline.
Check that negative inputs still fail for the expected reason and that unknown
solver results cannot pass. A change to a theorem lock, coverage list or CI
job deserves the same scrutiny as a change to checker code.

## Required manual GitHub configuration

A workflow in the proposed revision can change its own checks. Repository
administrators must configure branch protection and code-owner approval
outside the revision. Protect `main` against force pushes, assign trusted
maintainers to protected paths in `CODEOWNERS`, and require review and the
[CI](../.github/workflows/ci.yml) and [formal verification](../.github/workflows/formal-verification.yml)
checks. A policy check run from the trusted base provides an additional
independent comparison. Local tests cannot attest to remote settings.

## Limits

- The proof starts at IR. Review DSL lowering and host argument construction
  separately. Addresses must meet the declared allocation and launch contract.
- LDS phase grouping, broadcasts and descriptor suppression are model assumptions.
  Hardware counters and device tests are needed to evaluate them on silicon.
- Bit-exact round trips and LLVM comparisons test the backend. They do not
  establish a compiler correctness theorem or floating-point error bound.
- The checks assume a trusted build host, tools, dependencies and repository
  administrators. They cannot protect against a compromised runner.
