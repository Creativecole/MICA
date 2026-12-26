"""Proof-Carrying Verification Artifact builder, canonical SHA-256 binding, and tamper checker.

Conforms strictly to `formal/specs/proof_artifact_schema.json` (`mica.proof.v1`).
Certificates bind verification results to canonical digests of compiled IR, rendered
assembly, ELF64 code objects, kernel ABI arguments, target, compile options, formal
specifications, preconditions, and verifier code. Verification always recomputes
every digest from live artifacts rather than trusting stored hashes.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from mica.compiler import CompiledKernel

SCHEMA_VERSION = "mica.proof.v1"
SPEC_VERSION = "mica.formal.v1"
VERIFIER_VERSION = "0.1.0"

KERNEL_TARGETS = {"gemm_mxfp4": ("gfx950",)}


def kernel_targets(key: str) -> tuple[str, ...]:
    return KERNEL_TARGETS.get(key, ("gfx942", "gfx950"))


VALID_STATUSES: tuple[str, ...] = (
    "PROVED",
    "CHECKED",
    "CONDITIONAL",
    "FAILED",
    "UNKNOWN",
    "UNSUPPORTED",
    "TIMEOUT",
    "UNAVAILABLE",
)

NON_PASSING_STATUSES: frozenset[str] = frozenset(
    {"CONDITIONAL", "FAILED", "UNKNOWN", "UNSUPPORTED", "TIMEOUT", "UNAVAILABLE"}
)

VALID_TARGETS: frozenset[str] = frozenset({"gfx942", "gfx950", "target-independent"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_REQUIRED_TOP_LEVEL_FIELDS: tuple[str, ...] = (
    "schema_version",
    "input_artifact",
    "target",
    "kernel_symbol",
    "spec_version",
    "spec_sha256",
    "verifier_version",
    "verifier_sha256",
    "proof_backend",
    "status",
    "preconditions",
    "preconditions_satisfiable",
    "trusted_assumptions",
    "proved_properties",
    "unsupported_properties",
    "counterexamples",
    "proof_artifact_location",
    "coverage",
)

_REQUIRED_COVERAGE_FIELDS: tuple[str, ...] = (
    "ir_verified",
    "host_only",
    "total_obligations",
    "proved_obligations",
    "checked_obligations",
    "unsupported_obligations",
)

_COVERAGE_MANIFEST = "formal/specs/coverage_manifest.json"


def lean_inventory_errors(audit: Mapping[str, Any], required: Mapping[str, Any]) -> list[str]:
    """Match names as well as counts so duplicate records cannot hide missing locks."""
    errors: list[str] = []
    if audit.get("status") != "ok":
        errors.append("Lean kernel audit did not finish successfully")
    for field in ("spec_version", "lean_toolchain", "allowed_axioms"):
        if audit.get(field) != required[field]:
            errors.append(f"Lean audit {field} differs from the specification")
    rows = audit.get("theorems")
    theorem_names = [r.get("name") if isinstance(r, dict) else None for r in rows] if isinstance(rows, list) else []
    for field, count, names in (
        ("required_definitions", "locked_def_count", audit.get("locked_defs")),
        ("required_theorems", "theorem_count", theorem_names),
    ):
        expected = required.get(field)
        if not expected or len(expected) != len(set(expected)):
            errors.append(f"{field} must list unique names")
        elif (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
              or sorted(names) != sorted(expected) or audit.get(count) != len(expected)):
            errors.append(f"Lean audit {count} or names differ from {field}")
    return errors


def protected_paths(repo_root: Path) -> dict[str, str]:
    """Read the review surface. A source belongs to one digest or to review alone."""
    data = json.loads((repo_root / _COVERAGE_MANIFEST).read_text(encoding="utf-8"))
    paths = data.get("protected_paths")
    if not isinstance(paths, dict) or paths.get(_COVERAGE_MANIFEST) != "spec":
        raise ValueError("coverage manifest must include itself in the specification digest")
    for rel, role in paths.items():
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != rel.removesuffix("/") or not path.parts:
            raise ValueError(f"invalid protected path {rel!r}")
        if role not in ("spec", "verifier", "review") or (rel.endswith("/") and role != "review"):
            raise ValueError(f"invalid protection role for {rel!r}")
    if "verifier" not in paths.values():
        raise ValueError("coverage manifest has no verifier sources")
    return paths


def default_repo_root() -> Path:
    """Returns the MICA repository root derived relative to this module."""
    return Path(__file__).resolve().parents[2]


def ensure_repo_on_syspath(repo_root: str | Path | None = None) -> Path:
    """Ensures the checkout root (containing `kernels/`) is importable from console entry points."""
    import sys

    root = Path(repo_root) if repo_root is not None else default_repo_root()
    root_str = str(root)
    if (root / "kernels").is_dir() and root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministically encodes a JSON-compatible object to UTF-8 ASCII-escaped bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Returns lowercase 64-hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Returns lowercase 64-hex SHA-256 digest of UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    """Returns lowercase 64-hex SHA-256 digest of canonically serialized JSON."""
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: str | Path) -> str:
    """Returns lowercase 64-hex SHA-256 digest of a file's raw bytes."""
    return sha256_bytes(Path(path).read_bytes())


def _hash_optional_input(value: Any) -> str | None:
    """Hashes a live artifact payload (`bytes`, `str`, or JSON object) or returns None."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return sha256_bytes(bytes(value))
    if isinstance(value, str):
        return sha256_text(value)
    return sha256_json(value)


def _surface_digest(repo_root: str | Path | None, role: str) -> str:
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    digests = {}
    for rel, assigned in protected_paths(root).items():
        if assigned != role:
            continue
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"required {role} file missing: {rel}")
        digests[rel] = sha256_file(path)
    return sha256_json(digests)


def compute_spec_sha256(repo_root: str | Path | None = None) -> str:
    """Hash the specification, Lean sources and coverage manifest."""
    return _surface_digest(repo_root, "spec")


def compute_verifier_sha256(repo_root: str | Path | None = None) -> str:
    """Hash all declared verifier sources, including ISA tables and instruction semantics."""
    return _surface_digest(repo_root, "verifier")


@dataclass(frozen=True)
class ProofSurface:
    """A single invocation binds all its artifacts to the same source snapshot."""

    root: Path
    spec: str
    verifier: str

    @classmethod
    def read(cls, root: str | Path | None = None) -> ProofSurface:
        path = default_repo_root() if root is None else Path(root)
        return cls(path, compute_spec_sha256(path), compute_verifier_sha256(path))


@dataclass
class KernelProof:
    """One compilation for the two checks of a single kernel and target."""

    surface: ProofSurface
    key: str
    target: str
    compiled: CompiledKernel | None = None
    code: bytes | None = None
    live_inputs: dict[str, Any] = field(default_factory=dict)

    def artifact(self, *, ir: Any, args: Any, compile_options: Any, preconditions: Sequence[str],
                 **metadata: Any) -> dict[str, Any]:
        compiled = self.compiled
        if compiled is None or compiled.target != self.target:
            raise ValueError("missing or mismatched compilation for kernel proof")
        if self.code is None:
            self.code = compiled.emit_co()
        self.live_inputs = dict(target=self.target, ir=ir, asm=compiled.asm, co=self.code,
                                args=args, compile_options=compile_options, preconditions=preconditions)
        return build_proof_artifact(
            **self.live_inputs, **metadata, kernel_symbol=compiled.name,
            spec_sha256=self.surface.spec, verifier_sha256=self.surface.verifier, repo_root=self.surface.root,
        )


def compute_input_artifact_sha256(
    canonical_inputs: Mapping[str, Any],
    *,
    spec_sha256: str,
    verifier_sha256: str,
    verifier_version: str = VERIFIER_VERSION,
) -> str:
    """Computes the top-level `input_artifact.sha256` binding all canonical inputs and verifier."""
    payload = {
        "canonical_inputs": dict(canonical_inputs),
        "spec_sha256": spec_sha256,
        "verifier_sha256": verifier_sha256,
        "verifier_version": verifier_version,
    }
    return sha256_json(payload)


def _normalize_target(target: str) -> str:
    low = target.lower()
    if low in ("gfx942", "gfx950", "target-independent"):
        return low
    return target


def build_canonical_inputs(
    *,
    target: str,
    spec_sha256: str,
    preconditions: Sequence[str],
    ir: Any = None,
    asm: str | bytes | None = None,
    co: bytes | bytearray | None = None,
    args: Any = None,
    compile_options: Any = None,
    ir_sha256: str | None = None,
    asm_sha256: str | None = None,
    co_sha256: str | None = None,
    args_sha256: str | None = None,
    compile_options_sha256: str | None = None,
) -> dict[str, str | None]:
    """Builds the canonical_inputs digest map for `mica.proof.v1`."""
    norm_target = _normalize_target(target)
    return {
        "ir_sha256": _hash_optional_input(ir) if ir is not None else ir_sha256,
        "asm_sha256": _hash_optional_input(asm) if asm is not None else asm_sha256,
        "co_sha256": _hash_optional_input(co) if co is not None else co_sha256,
        "args_sha256": _hash_optional_input(args) if args is not None else args_sha256,
        "compile_options_sha256": (
            _hash_optional_input(compile_options)
            if compile_options is not None
            else compile_options_sha256
        ),
        "target": norm_target,
        "spec_sha256": spec_sha256,
        "preconditions_sha256": sha256_json(list(preconditions)),
    }


def build_proof_artifact(
    *,
    kind: str,
    target: str,
    kernel_symbol: str,
    proof_backend: str,
    status: str,
    preconditions: Sequence[str],
    preconditions_satisfiable: bool | None,
    trusted_assumptions: Sequence[str],
    proved_properties: Sequence[Mapping[str, Any]],
    unsupported_properties: Sequence[Mapping[str, Any]] = (),
    counterexamples: Sequence[Mapping[str, Any]] = (),
    proof_artifact_location: str = "",
    coverage: Mapping[str, Any],
    elapsed_ms: float = 0.0,
    preconditions_witness: Mapping[str, Any] | None = None,
    ir: Any = None,
    asm: str | bytes | None = None,
    co: bytes | bytearray | None = None,
    args: Any = None,
    compile_options: Any = None,
    ir_sha256: str | None = None,
    asm_sha256: str | None = None,
    co_sha256: str | None = None,
    args_sha256: str | None = None,
    compile_options_sha256: str | None = None,
    spec_sha256: str | None = None,
    verifier_sha256: str | None = None,
    spec_version: str = SPEC_VERSION,
    verifier_version: str = VERIFIER_VERSION,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Constructs a complete `mica.proof.v1` Proof-Carrying Verification Artifact."""
    norm_target = _normalize_target(target)
    if norm_target not in VALID_TARGETS:
        raise ValueError(f"invalid target {target!r}; expected one of {sorted(VALID_TARGETS)}")
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid status {status!r}; expected one of {VALID_STATUSES}")

    resolved_spec_sha = (
        spec_sha256 if spec_sha256 is not None else compute_spec_sha256(repo_root)
    )
    resolved_verifier_sha = (
        verifier_sha256 if verifier_sha256 is not None else compute_verifier_sha256(repo_root)
    )

    pre_list = [str(p) for p in preconditions]
    canonical_inputs = build_canonical_inputs(
        target=norm_target,
        spec_sha256=resolved_spec_sha,
        preconditions=pre_list,
        ir=ir,
        asm=asm,
        co=co,
        args=args,
        compile_options=compile_options,
        ir_sha256=ir_sha256,
        asm_sha256=asm_sha256,
        co_sha256=co_sha256,
        args_sha256=args_sha256,
        compile_options_sha256=compile_options_sha256,
    )
    input_sha = compute_input_artifact_sha256(
        canonical_inputs,
        spec_sha256=resolved_spec_sha,
        verifier_sha256=resolved_verifier_sha,
        verifier_version=verifier_version,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "input_artifact": {
            "kind": kind,
            "sha256": input_sha,
            "canonical_inputs": canonical_inputs,
        },
        "target": norm_target,
        "kernel_symbol": kernel_symbol,
        "spec_version": spec_version,
        "spec_sha256": resolved_spec_sha,
        "verifier_version": verifier_version,
        "verifier_sha256": resolved_verifier_sha,
        "proof_backend": proof_backend,
        "status": status,
        "preconditions": pre_list,
        "preconditions_satisfiable": preconditions_satisfiable,
        "preconditions_witness": dict(preconditions_witness) if preconditions_witness is not None else None,
        "trusted_assumptions": [str(a) for a in trusted_assumptions],
        "proved_properties": [dict(p) for p in proved_properties],
        "unsupported_properties": [dict(u) for u in unsupported_properties],
        "counterexamples": [dict(c) for c in counterexamples],
        "proof_artifact_location": proof_artifact_location,
        "coverage": dict(coverage),
        "elapsed_ms": round(max(0.0, float(elapsed_ms)), 3),
    }


def _is_smt_certificate(cert: Mapping[str, Any]) -> bool:
    input_art = cert.get("input_artifact")
    kind = str(input_art.get("kind", "")) if isinstance(input_art, Mapping) else ""
    if kind == "kernel_address_safety":
        return True
    backend = str(cert.get("proof_backend", "")).lower()
    if "z3" in backend or "smt" in backend:
        return True
    props = cert.get("proved_properties")
    if isinstance(props, list):
        for p in props:
            if isinstance(p, Mapping):
                pb = str(p.get("backend", "")).lower()
                if "z3" in pb or "smt" in pb:
                    return True
    return False


def verify_proof_artifact_binding(
    cert: Mapping[str, Any],
    *,
    live_inputs: Mapping[str, Any],
    expected_spec_sha256: str,
    expected_verifier_sha256: str,
    expected_verifier_version: str = VERIFIER_VERSION,
    expected_kernel_symbol: str | None = None,
    expected_kind: str | None = None,
) -> tuple[bool, list[str]]:
    """Independently re-verifies a `mica.proof.v1` certificate against live inputs.

    Never trusts stored hashes or self-declared fields alone: every SHA-256 digest is
    recomputed directly from `live_inputs`, `expected_spec_sha256`,
    `expected_verifier_sha256`, and `expected_verifier_version`. Rejects any non-passing
    status (`CONDITIONAL`, `FAILED`, `UNKNOWN`, `UNSUPPORTED`, `TIMEOUT`, `UNAVAILABLE`),
    empty obligations, vacuous preconditions, unsupported properties, counterexamples,
    schema/version errors, or digest mismatches.
    """
    reasons: list[str] = []

    if not isinstance(cert, Mapping):
        return False, ["certificate must be a JSON object"]

    # 1. Required fields and schema version.
    for key in _REQUIRED_TOP_LEVEL_FIELDS:
        if key not in cert:
            reasons.append(f"missing required field '{key}'")
    if cert.get("schema_version") != SCHEMA_VERSION:
        reasons.append(
            f"schema_version mismatch: got {cert.get('schema_version')!r}, expected {SCHEMA_VERSION!r}"
        )
    if cert.get("spec_version") != SPEC_VERSION:
        reasons.append(
            f"spec_version mismatch: got {cert.get('spec_version')!r}, expected {SPEC_VERSION!r}"
        )

    target = cert.get("target")
    if target not in VALID_TARGETS:
        reasons.append(f"invalid target {target!r}")

    status = cert.get("status")
    if status not in VALID_STATUSES:
        reasons.append(f"invalid status {status!r}")
    elif status in NON_PASSING_STATUSES:
        reasons.append(f"non-passing status {status!r} rejected")

    input_art = cert.get("input_artifact")
    cert_kind = str(input_art.get("kind", "")) if isinstance(input_art, Mapping) else ""
    exp_kind = expected_kind if expected_kind is not None else live_inputs.get("kind")
    if exp_kind is not None and cert_kind != str(exp_kind):
        reasons.append(f"input_artifact.kind mismatch: cert={cert_kind!r}, expected={exp_kind!r}")

    exp_sym = expected_kernel_symbol if expected_kernel_symbol is not None else live_inputs.get("kernel_symbol")
    if exp_sym is not None and cert.get("kernel_symbol") != str(exp_sym):
        reasons.append(
            f"kernel_symbol mismatch: cert={cert.get('kernel_symbol')!r}, expected={exp_sym!r}"
        )

    # 2. Preconditions satisfiability (anti-vacuity).
    pre_sat = cert.get("preconditions_satisfiable")
    if pre_sat is False:
        reasons.append("preconditions_satisfiable is False (vacuous preconditions)")
    if _is_smt_certificate(cert) and pre_sat is not True:
        reasons.append("SMT certificate must have preconditions_satisfiable == True")

    # 3. Validate proved_properties, unsupported_properties, counterexamples, coverage.
    proved_props = cert.get("proved_properties")
    if not isinstance(proved_props, list) or len(proved_props) == 0:
        reasons.append("proved_properties must be a non-empty list")
    else:
        for idx, prop in enumerate(proved_props):
            if not isinstance(prop, Mapping):
                reasons.append(f"proved_properties[{idx}] must be an object")
                continue
            for req in ("id", "domain", "statement", "status", "backend"):
                if req not in prop:
                    reasons.append(f"proved_properties[{idx}] missing '{req}'")
            pstatus = prop.get("status")
            if pstatus not in VALID_STATUSES:
                reasons.append(f"proved_properties[{idx}] invalid status {pstatus!r}")
            elif pstatus in NON_PASSING_STATUSES:
                reasons.append(f"proved_properties[{idx}] has non-passing status {pstatus!r}")

    unsupported_props = cert.get("unsupported_properties")
    if not isinstance(unsupported_props, list):
        reasons.append("unsupported_properties must be a list")
    elif len(unsupported_props) > 0:
        reasons.append("accepted certificate cannot contain unsupported_properties")

    counterexamples = cert.get("counterexamples")
    if not isinstance(counterexamples, list):
        reasons.append("counterexamples must be a list")
    elif len(counterexamples) > 0:
        reasons.append("accepted certificate cannot contain counterexamples")

    coverage = cert.get("coverage")
    if not isinstance(coverage, Mapping):
        reasons.append("coverage must be an object")
    else:
        for req in _REQUIRED_COVERAGE_FIELDS:
            if req not in coverage:
                reasons.append(f"coverage missing '{req}'")
        total_ob = coverage.get("total_obligations", 0)
        proved_ob = coverage.get("proved_obligations", 0)
        checked_ob = coverage.get("checked_obligations", 0)
        unsup_ob = coverage.get("unsupported_obligations", 0)
        if not isinstance(total_ob, int) or total_ob <= 0:
            reasons.append("coverage.total_obligations must be > 0")
        if isinstance(proved_ob, int) and isinstance(checked_ob, int) and isinstance(total_ob, int):
            if proved_ob + checked_ob != total_ob:
                reasons.append(
                    f"coverage mismatch: proved({proved_ob}) + checked({checked_ob}) != total({total_ob})"
                )
        if unsup_ob != 0:
            reasons.append(f"accepted certificate must have coverage.unsupported_obligations == 0 (got {unsup_ob})")
        if cert_kind == "kernel_address_safety":
            if status != "PROVED":
                reasons.append(f"kernel_address_safety certificate must have status PROVED, got {status!r}")
            if coverage.get("ir_verified") is not True or coverage.get("host_only") is not False:
                reasons.append("kernel_address_safety certificate must have ir_verified=True and host_only=False")
            tot_mem = coverage.get("total_memory_ops", 0)
            prv_mem = coverage.get("proved_memory_ops", 0)
            unm_mem = coverage.get("unmodeled_ops", 0)
            if not isinstance(tot_mem, int) or tot_mem <= 0 or prv_mem != tot_mem or unm_mem != 0:
                reasons.append(
                    f"kernel_address_safety memory op coverage incomplete: proved={prv_mem}/{tot_mem}, unmodeled={unm_mem}"
                )
        elif cert_kind == "regalloc_translation_validation":
            if status not in ("CHECKED", "PROVED"):
                reasons.append(f"regalloc certificate must have status CHECKED/PROVED, got {status!r}")
            if coverage.get("ir_verified") is not True or coverage.get("host_only") is not False:
                reasons.append("regalloc certificate must have ir_verified=True and host_only=False")

    # 4. Validate spec and verifier version/hashes.
    cert_spec_sha = cert.get("spec_sha256")
    if not isinstance(cert_spec_sha, str) or not _SHA256_RE.match(cert_spec_sha):
        reasons.append("spec_sha256 is not a valid 64-hex SHA-256 digest")
    elif cert_spec_sha != expected_spec_sha256:
        reasons.append("spec_sha256 mismatch against live specification")

    cert_verifier_sha = cert.get("verifier_sha256")
    if not isinstance(cert_verifier_sha, str) or not _SHA256_RE.match(cert_verifier_sha):
        reasons.append("verifier_sha256 is not a valid 64-hex SHA-256 digest")
    elif cert_verifier_sha != expected_verifier_sha256:
        reasons.append("verifier_sha256 mismatch against live verifier code")

    cert_verifier_ver = cert.get("verifier_version")
    if cert_verifier_ver != expected_verifier_version:
        reasons.append(
            f"verifier_version mismatch: got {cert_verifier_ver!r}, expected {expected_verifier_version!r}"
        )

    # 5. Recompute every canonical_inputs digest from live_inputs and verify exact equality.
    input_art = cert.get("input_artifact")
    if not isinstance(input_art, Mapping):
        reasons.append("input_artifact must be an object")
        return False, reasons

    stored_input_sha = input_art.get("sha256")
    if not isinstance(stored_input_sha, str) or not _SHA256_RE.match(stored_input_sha):
        reasons.append("input_artifact.sha256 is not a valid 64-hex SHA-256 digest")

    stored_ci = input_art.get("canonical_inputs")
    if not isinstance(stored_ci, Mapping):
        reasons.append("input_artifact.canonical_inputs must be an object")
        return False, reasons

    # Live target & preconditions check.
    live_target = _normalize_target(str(live_inputs["target"])) if "target" in live_inputs else target
    if live_target != target:
        reasons.append(f"target mismatch: cert={target!r}, live={live_target!r}")
    if stored_ci.get("target") != live_target:
        reasons.append(
            f"canonical_inputs.target mismatch: cert={stored_ci.get('target')!r}, live={live_target!r}"
        )

    cert_pre = cert.get("preconditions")
    if not isinstance(cert_pre, list) or not all(isinstance(p, str) for p in cert_pre):
        reasons.append("preconditions must be a list of strings")
        live_pre: list[str] = []
    else:
        live_pre = list(live_inputs["preconditions"]) if "preconditions" in live_inputs else list(cert_pre)
        if live_pre != cert_pre:
            reasons.append("preconditions mismatch against live preconditions")

    live_pre_sha = sha256_json(live_pre)
    if stored_ci.get("preconditions_sha256") != live_pre_sha:
        reasons.append("canonical_inputs.preconditions_sha256 mismatch")

    if stored_ci.get("spec_sha256") != expected_spec_sha256:
        reasons.append("canonical_inputs.spec_sha256 mismatch against live specification")

    recomputed_ci: dict[str, str | None] = {
        "target": str(live_target),
        "spec_sha256": expected_spec_sha256,
        "preconditions_sha256": live_pre_sha,
    }

    for raw_key, hash_key in (
        ("ir", "ir_sha256"),
        ("asm", "asm_sha256"),
        ("co", "co_sha256"),
        ("args", "args_sha256"),
        ("compile_options", "compile_options_sha256"),
    ):
        live_val = live_inputs.get(raw_key)
        live_digest = _hash_optional_input(live_val)
        stored_digest = stored_ci.get(hash_key)
        recomputed_ci[hash_key] = live_digest
        if stored_digest != live_digest:
            reasons.append(
                f"canonical_inputs.{hash_key} mismatch: cert={stored_digest!r}, live={live_digest!r}"
            )

    expected_input_sha = compute_input_artifact_sha256(
        recomputed_ci,
        spec_sha256=expected_spec_sha256,
        verifier_sha256=expected_verifier_sha256,
        verifier_version=expected_verifier_version,
    )
    if stored_input_sha != expected_input_sha:
        reasons.append(
            f"input_artifact.sha256 mismatch: cert={stored_input_sha!r}, expected={expected_input_sha!r}"
        )

    return len(reasons) == 0, reasons


def save_proof_artifact(cert: Mapping[str, Any], path: str | Path) -> Path:
    """Writes a proof certificate to disk in canonical indented JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def load_proof_artifact(path: str | Path) -> dict[str, Any]:
    """Loads a JSON proof certificate from disk."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("proof artifact JSON root must be an object")
    return data
