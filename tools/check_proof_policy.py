"""Anti-reward-hacking proof policy and protected-surface auditor for MICA.

Enforces:
1. Lean 4 kernel theorem-lock and axiom audit (`formal/lean/Mica/AuditAxioms.lean`) against
   `formal/specs/required_theorems.json` — zero `sorryAx`, zero `Lean.ofReduceBool`,
   zero `Lean.trustCompiler`, zero custom axioms, zero weakened signatures.
2. Defense-in-depth source scan across `formal/lean/Mica/*.lean` for forbidden bypasses
   (`sorry`, `admit`, `axiom`, `native_decide`, `bv_decide`, `unsafe`, `implemented_by`, `extern`).
3. Verification report policy check (`--report path/to/report.json`):
   - All required modules, registered kernels, and targets (gfx942, gfx950) present and non-empty.
   - Zero `FAILED`, `UNKNOWN`, `TIMEOUT`, `UNAVAILABLE`, or `UNSUPPORTED` artifacts.
   - Every SMT `PROVED` artifact has `preconditions_satisfiable == True` and `ir_verified == True`.
   - Live `spec_sha256` and `verifier_sha256` match the current repository.
4. Optional protected-surface diff check (`--diff-base <git-ref>`): flags any modified
   protected verification files for mandatory human maintainer review.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from mica.verify_artifact import (
    NON_PASSING_STATUSES,
    SCHEMA_VERSION,
    SPEC_VERSION,
    VERIFIER_VERSION,
    compute_input_artifact_sha256,
    compute_spec_sha256,
    compute_verifier_sha256,
    default_repo_root,
    lean_inventory_errors,
    protected_paths,
    sha256_json,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Token-level defense-in-depth patterns forbidden in proof modules (excluding AuditAxioms/SpecLock comments).
_FORBIDDEN_LEAN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom_decl", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("bv_decide", re.compile(r"\bbv_decide\b")),
    ("unsafe_kw", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?unsafe\b")),
    ("implemented_by", re.compile(r"@\[[^\]]*\bimplemented_by\b")),
    ("extern_attr", re.compile(r"@\[[^\]]*\bextern\b")),
)


# A quote inside a character literal must not consume the rest of the file.
_LEAN_CHAR = re.compile(r"'(?:[^'\\\n]|\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.))'")


def _strip_lean_comments_and_strings(source: str) -> str:
    """Removes Lean line comments `-- ...`, nested block comments `/- ... -/`, and string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_str = False
    while i < n:
        if block_depth > 0:
            if i + 1 < n and source[i : i + 2] == "/-":
                block_depth += 1
                i += 2
            elif i + 1 < n and source[i : i + 2] == "-/":
                block_depth -= 1
                i += 2
            else:
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            if source[i] == "\n":
                out.append("\n")
            if source[i] == "\\" and i + 1 < n:
                i += 2
            elif source[i] == '"':
                in_str = False
                out.append('""')
                i += 1
            else:
                i += 1
            continue
        if i + 1 < n and source[i : i + 2] == "--":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if i + 1 < n and source[i : i + 2] == "/-":
            out.append(" ")
            block_depth = 1
            i += 2
            continue
        if source[i] == "'" and (ch := _LEAN_CHAR.match(source, i)):
            out.append("''")
            i = ch.end()
            continue
        if source[i] == '"':
            in_str = True
            i += 1
            continue
        out.append(source[i])
        i += 1
    return "".join(out)


def scan_lean_sources(repo_root: Path) -> list[str]:
    """Defense-in-depth scan of `formal/lean/Mica/*.lean` for forbidden proof bypasses."""
    lean_dir = repo_root / "formal" / "lean" / "Mica"
    errors: list[str] = []
    lean_files = sorted(lean_dir.rglob("*.lean"))
    if (entry := lean_dir.with_suffix(".lean")).is_file():
        lean_files.append(entry)
    if not lean_files:
        return [f"no Lean proof files found in {lean_dir}"]
    for path in lean_files:
        if path.name == "AuditAxioms.lean":
            # AuditAxioms.lean inspects axioms via Lean metaprogramming; only disallow sorry/admit/axiom decls.
            cleaned = _strip_lean_comments_and_strings(path.read_text(encoding="utf-8"))
            for tag, pat in _FORBIDDEN_LEAN_PATTERNS[:5]:
                if pat.search(cleaned):
                    errors.append(f"{path.relative_to(repo_root)}: forbidden Lean token `{tag}`")
            continue
        cleaned = _strip_lean_comments_and_strings(path.read_text(encoding="utf-8"))
        for tag, pat in _FORBIDDEN_LEAN_PATTERNS:
            for match in pat.finditer(cleaned):
                lineno = cleaned.count("\n", 0, match.start()) + 1
                errors.append(f"{path.relative_to(repo_root)}:{lineno}: forbidden Lean construct `{tag}`")
    return errors


def check_lean_kernel_audit(repo_root: Path) -> tuple[list[str], dict[str, Any] | None]:
    """Runs `lake env lean Mica/AuditAxioms.lean` and validates against `required_theorems.json`."""
    errors: list[str] = []
    req_path = repo_root / "formal" / "specs" / "required_theorems.json"
    req_doc = json.loads(req_path.read_text(encoding="utf-8"))
    required_theorems: list[str] = list(req_doc["required_theorems"])
    allowed_axioms = set(req_doc["allowed_axioms"])
    forbidden_axioms = set(req_doc["forbidden_axioms"])

    toolchain_file = repo_root / "formal" / "lean" / "lean-toolchain"
    actual_tc = toolchain_file.read_text(encoding="utf-8").strip()
    if actual_tc != req_doc["lean_toolchain"]:
        errors.append(
            f"lean-toolchain mismatch: file has {actual_tc!r}, required_theorems.json requires {req_doc['lean_toolchain']!r}"
        )

    lake_bin = shutil.which("lake")
    if lake_bin is None:
        errors.append("`lake` not found on PATH; cannot run Lean 4 kernel axiom audit (fail-closed)")
        return errors, None

    proc = subprocess.run(
        [lake_bin, "env", "lean", "Mica/AuditAxioms.lean"],
        cwd=repo_root / "formal" / "lean",
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        errors.append(f"Lean AuditAxioms.lean failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
        return errors, None

    raw = proc.stdout.strip()
    try:
        audit_doc = json.loads(raw)
    except json.JSONDecodeError:
        s, e = raw.find("{"), raw.rfind("}")
        if s == -1 or e <= s:
            errors.append(f"could not parse JSON from AuditAxioms.lean: {raw[:300]}")
            return errors, None
        try:
            audit_doc = json.loads(raw[s : e + 1])
        except json.JSONDecodeError:
            errors.append(f"invalid JSON slice from AuditAxioms.lean: {raw[s : min(e + 1, s + 300)]}")
            return errors, None

    errors.extend(lean_inventory_errors(audit_doc, req_doc))
    by_name = {
        row["name"]: row for row in audit_doc.get("theorems", [])
        if isinstance(row, dict) and isinstance(row.get("name"), str)
    }
    for name in required_theorems:
        row = by_name.get(name)
        if row is None:
            errors.append(f"required Lean theorem missing from kernel audit: `{name}`")
            continue
        if row.get("spec_locked") is not True or row.get("kind") != "theorem":
            errors.append(f"theorem `{name}` is not verified against SpecLock")
        axioms = set(row.get("axioms", []))
        bad_forbid = sorted(axioms & forbidden_axioms)
        bad_unapproved = sorted(axioms - allowed_axioms)
        if bad_forbid:
            errors.append(f"theorem `{name}` depends on FORBIDDEN axioms: {bad_forbid}")
        if bad_unapproved:
            errors.append(f"theorem `{name}` depends on unapproved axioms: {bad_unapproved}")

    return errors, audit_doc


def check_report_policy(repo_root: Path, report_path: Path) -> list[str]:
    """Audits a verification report bundle against `coverage_manifest.json` and anti-reward-hacking rules."""
    errors: list[str] = []
    manifest = json.loads((repo_root / "formal" / "specs" / "coverage_manifest.json").read_text(encoding="utf-8"))
    req_theorems_doc = json.loads((repo_root / "formal" / "specs" / "required_theorems.json").read_text(encoding="utf-8"))
    required_theorems = list(req_theorems_doc["required_theorems"])
    report = json.loads(report_path.read_text(encoding="utf-8"))

    artifacts: list[dict[str, Any]]
    if "artifacts" in report and isinstance(report["artifacts"], list):
        artifacts = report["artifacts"]
        if report.get("overall_status") not in ("PROVED", "CHECKED"):
            errors.append(f"bundle overall_status is non-passing: {report.get('overall_status')!r}")
        if report.get("total_artifacts") != len(artifacts):
            errors.append(
                f"bundle total_artifacts mismatch: declared={report.get('total_artifacts')}, actual={len(artifacts)}"
            )
    elif "schema_version" in report and "input_artifact" in report:
        artifacts = [report]
    else:
        return [f"unrecognized report structure in {report_path}"]

    if not artifacts:
        return ["verification report executed zero proof artifacts (fail-closed)"]

    live_spec_sha = compute_spec_sha256(repo_root)
    live_verifier_sha = compute_verifier_sha256(repo_root)

    seen_kinds: set[str] = set()
    seen_addr: set[tuple[str, str]] = set()
    seen_reg: set[tuple[str, str]] = set()

    from mica.verify_regalloc import _build_kernel_def

    symbols = {
        (_build_kernel_def(key, target).name, target): key
        for target in manifest["required_targets"]
        for key in set(manifest["required_kernels"]) | set(manifest["required_regalloc_kernels"])
        if target in manifest["kernel_targets"].get(key, manifest["required_targets"])
    }
    seen_artifacts: set[tuple[str, str, str]] = set()
    for idx, art in enumerate(artifacts):
        label = f"artifact[{idx}]({art.get('kernel_symbol')}/{art.get('target')})"
        if art.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"{label}: invalid schema_version {art.get('schema_version')!r}")
        if art.get("spec_version") != SPEC_VERSION:
            errors.append(f"{label}: invalid spec_version {art.get('spec_version')!r}")
        if art.get("verifier_version") != VERIFIER_VERSION:
            errors.append(f"{label}: invalid verifier_version {art.get('verifier_version')!r}")
        status = art.get("status")
        if status in NON_PASSING_STATUSES or status not in ("PROVED", "CHECKED"):
            errors.append(f"{label}: non-passing status {status!r}")
        if art.get("spec_sha256") != live_spec_sha:
            errors.append(f"{label}: stale spec_sha256 (does not match live repository specs)")
        if art.get("verifier_sha256") != live_verifier_sha:
            errors.append(f"{label}: stale verifier_sha256 (does not match live verifier code)")

        input_art = art.get("input_artifact")
        if not isinstance(input_art, dict):
            errors.append(f"{label}: input_artifact must be an object")
            continue
        kind = str(input_art.get("kind", ""))
        seen_kinds.add(kind)
        identity = kind, str(art.get("kernel_symbol")), str(art.get("target"))
        if identity in seen_artifacts:
            errors.append(f"{label}: duplicate proof artifact {kind}")
        seen_artifacts.add(identity)

        ci = input_art.get("canonical_inputs")
        if not isinstance(ci, dict):
            errors.append(f"{label}: input_artifact.canonical_inputs must be an object")
        else:
            if ci.get("spec_sha256") != live_spec_sha:
                errors.append(f"{label}: canonical_inputs.spec_sha256 mismatch")
            if ci.get("target") != art.get("target"):
                errors.append(f"{label}: canonical_inputs.target mismatch")
            pre_list = art.get("preconditions")
            if not isinstance(pre_list, list) or ci.get("preconditions_sha256") != sha256_json(pre_list):
                errors.append(f"{label}: canonical_inputs.preconditions_sha256 mismatch")
            expected_input_sha = compute_input_artifact_sha256(
                ci,
                spec_sha256=live_spec_sha,
                verifier_sha256=live_verifier_sha,
                verifier_version=VERIFIER_VERSION,
            )
            if input_art.get("sha256") != expected_input_sha:
                errors.append(f"{label}: input_artifact.sha256 internally inconsistent with canonical_inputs")

        proved_props = art.get("proved_properties")
        if not isinstance(proved_props, list) or len(proved_props) == 0:
            errors.append(f"{label}: proved_properties must be non-empty")
            proved_props = []
        else:
            for pidx, prop in enumerate(proved_props):
                pstatus = prop.get("status") if isinstance(prop, dict) else None
                if pstatus not in ("PROVED", "CHECKED"):
                    errors.append(f"{label}: proved_properties[{pidx}] has non-passing status {pstatus!r}")

        cov = art.get("coverage", {})
        tot_ob = cov.get("total_obligations", 0)
        prv_ob = cov.get("proved_obligations", 0)
        chk_ob = cov.get("checked_obligations", 0)
        if not isinstance(tot_ob, int) or tot_ob <= 0:
            errors.append(f"{label}: total_obligations == {tot_ob!r} (must be > 0)")
        if isinstance(tot_ob, int) and isinstance(prv_ob, int) and isinstance(chk_ob, int):
            if prv_ob + chk_ob != tot_ob:
                errors.append(f"{label}: proved({prv_ob}) + checked({chk_ob}) != total({tot_ob})")
            if len(proved_props) != tot_ob:
                errors.append(f"{label}: len(proved_properties)={len(proved_props)} != total_obligations={tot_ob}")
        if cov.get("unsupported_obligations", 0) != 0:
            errors.append(f"{label}: unsupported_obligations == {cov.get('unsupported_obligations')} != 0")
        if art.get("unsupported_properties"):
            errors.append(f"{label}: non-empty unsupported_properties")
        if art.get("counterexamples"):
            errors.append(f"{label}: non-empty counterexamples in passing artifact")

        if kind == "kernel_address_safety":
            if status != "PROVED":
                errors.append(f"{label}: address safety must be PROVED, got {status!r}")
            if art.get("preconditions_satisfiable") is not True:
                errors.append(f"{label}: preconditions_satisfiable must be True (anti-vacuity)")
            if not cov.get("ir_verified") or cov.get("host_only"):
                errors.append(f"{label}: address safety must verify compiled IR (ir_verified=True, host_only=False)")
            if cov.get("unmodeled_ops", 0) != 0:
                errors.append(f"{label}: unmodeled_ops == {cov.get('unmodeled_ops')} != 0")
            tot_mem = cov.get("total_memory_ops", 0)
            prv_mem = cov.get("proved_memory_ops", 0)
            if not isinstance(tot_mem, int) or tot_mem <= 0 or prv_mem != tot_mem:
                errors.append(f"{label}: incomplete memory op proof coverage ({prv_mem}/{tot_mem})")
            if isinstance(ci, dict):
                for hkey in ("ir_sha256", "asm_sha256", "co_sha256", "args_sha256", "compile_options_sha256"):
                    if not isinstance(ci.get(hkey), str) or not _SHA256_RE.match(ci[hkey]):
                        errors.append(f"{label}: missing/invalid {hkey} in canonical_inputs")
            kkey = symbols.get(identity[1:])
            if not kkey:
                errors.append(f"{label}: unknown kernel or target")
            else:
                seen_addr.add((kkey, str(art.get("target"))))
        elif kind == "regalloc_translation_validation":
            if not cov.get("ir_verified") or cov.get("host_only"):
                errors.append(f"{label}: regalloc validation must verify compiled IR (ir_verified=True, host_only=False)")
            if int(cov.get("checked_values", 0)) <= 0 or int(cov.get("checked_instructions", 0)) <= 0:
                errors.append(f"{label}: regalloc validation checked 0 values or instructions")
            if isinstance(ci, dict):
                for hkey in ("ir_sha256", "asm_sha256", "co_sha256", "args_sha256", "compile_options_sha256"):
                    if not isinstance(ci.get(hkey), str) or not _SHA256_RE.match(ci[hkey]):
                        errors.append(f"{label}: missing/invalid {hkey} in canonical_inputs")
            kkey = symbols.get(identity[1:])
            if not kkey:
                errors.append(f"{label}: unknown kernel or target")
            else:
                seen_reg.add((kkey, str(art.get("target"))))
        elif kind == "lean4_theorems":
            if status != "PROVED":
                errors.append(f"{label}: lean4_theorems must have status PROVED, got {status!r}")
            if prv_ob != len(required_theorems):
                errors.append(
                    f"{label}: lean4_theorems proved_obligations={prv_ob} != required={len(required_theorems)}"
                )
            seen_thms = {p.get("id") for p in proved_props if isinstance(p, dict)}
            missing_thms = [t for t in required_theorems if t not in seen_thms]
            if missing_thms:
                errors.append(f"{label}: missing required Lean theorems in artifact: {missing_thms[:5]}")
        elif kind == "layout_certificate_bridge":
            if status != "CHECKED":
                errors.append(f"{label}: layout_certificate_bridge must have status CHECKED, got {status!r}")
            cases = [p.get("id") for p in proved_props if isinstance(p, dict)]
            if sorted(cases) != sorted(manifest["required_layout_cases"]) or chk_ob != len(cases):
                errors.append(f"{label}: checked layout cases differ from the manifest")

    required_targets = list(manifest["required_targets"])
    required_kernels = list(manifest["required_kernels"])
    required_regalloc_kernels = list(manifest.get("required_regalloc_kernels", required_kernels))

    required_modules = manifest["required_modules"]
    if sorted(seen_kinds) != sorted(required_modules):
        errors.append(f"proof modules {sorted(seen_kinds)} differ from {required_modules}")
    for kind in ("lean4_theorems", "layout_certificate_bridge"):
        if kind not in seen_kinds:
            errors.append(f"missing required `{kind}` artifact in report")
        elif sum(k == kind for k, _, _ in seen_artifacts) != 1:
            errors.append(f"expected exactly one {kind} artifact")

    for tgt in required_targets:
        for k in required_kernels:
            if tgt in manifest["kernel_targets"].get(k, required_targets) and (k, tgt) not in seen_addr:
                errors.append(f"missing required SMT address safety proof for ({k}, {tgt})")
        for k in required_regalloc_kernels:
            if tgt in manifest["kernel_targets"].get(k, required_targets) and (k, tgt) not in seen_reg:
                errors.append(f"missing required regalloc validation for ({k}, {tgt})")

    return errors


def detect_protected_surface_changes(repo_root: Path, diff_base: str) -> list[str]:
    """Lists files modified relative to `diff_base` that fall inside `coverage_manifest.json:protected_paths`."""
    protected = protected_paths(repo_root)
    proc = subprocess.run(
        ["git", "--no-pager", "diff", "--name-only", "--no-renames", f"{diff_base}...HEAD"],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff against {diff_base!r} failed: {proc.stderr.strip()}")
    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    touched: list[str] = []
    for rel in changed:
        if any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in protected):
            touched.append(rel)
    return sorted(touched)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MICA formal verification proof-policy and axiom auditor.")
    parser.add_argument("--report", type=Path, default=None, help="Verify a generated `mica verify --all` JSON report")
    parser.add_argument("--skip-lean-kernel", action="store_true", help="Skip invoking `lake env lean` (for spec-only checks)")
    parser.add_argument("--diff-base", default=None, help="Git ref to diff against for protected-surface change detection")
    parser.add_argument("--fail-on-protected-diff", action="store_true", help="Exit 1 if any protected verification file changed")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    root = default_repo_root()
    errors: list[str] = []

    try:
        spec_digest = compute_spec_sha256(root)
        verifier_digest = compute_verifier_sha256(root)
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"policy_ok": False, "errors": [str(exc)]}))
        else:
            print(f"proof policy failed: {exc}", file=sys.stderr)
        return 1

    # 1. Defense-in-depth Lean source scan.
    errors.extend(scan_lean_sources(root))

    # 2. Lean kernel theorem-lock and axiom audit.
    audit_doc = None
    if not args.skip_lean_kernel:
        lean_errs, audit_doc = check_lean_kernel_audit(root)
        errors.extend(lean_errs)

    # 3. Verification report coverage & policy check (if supplied).
    if args.report is not None:
        if not args.report.is_file():
            errors.append(f"report file not found: {args.report}")
        else:
            errors.extend(check_report_policy(root, args.report))

    # 4. Protected surface diff check (advisory unless --fail-on-protected-diff).
    protected_touched: list[str] = []
    if args.diff_base is not None:
        try:
            protected_touched = detect_protected_surface_changes(root, args.diff_base)
            if protected_touched and args.fail_on_protected_diff:
                errors.append(
                    f"protected verification files modified ({len(protected_touched)}); human maintainer approval required"
                )
        except RuntimeError as exc:
            errors.append(str(exc))

    result = {
        "policy_ok": len(errors) == 0,
        "spec_sha256": spec_digest,
        "verifier_sha256": verifier_digest,
        "lean_theorems_audited": len(audit_doc.get("theorems", [])) if audit_doc else 0,
        "protected_surface_changes": protected_touched,
        "errors": errors,
    }

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        if result["policy_ok"]:
            print(
                f"PROOF POLICY OK: {result['lean_theorems_audited']} Lean theorems kernel-audited, "
                f"0 forbidden constructs, 0 policy violations."
            )
        else:
            print("PROOF POLICY FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
        if protected_touched:
            print(
                f"NOTICE: {len(protected_touched)} protected verification file(s) modified relative to {args.diff_base}: "
                + ", ".join(protected_touched)
            )

    return 0 if result["policy_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
