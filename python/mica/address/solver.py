"""Z3 queries, witness extraction and fail-closed obligation batches."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

from mica.address.model import ProofObligation


_STATUS_SEVERITY: dict[str, int] = {
    "PROVED": 0,
    "CHECKED": 1,
    "CONDITIONAL": 2,
    "UNAVAILABLE": 3,
    "UNSUPPORTED": 4,
    "UNKNOWN": 5,
    "TIMEOUT": 6,
    "FAILED": 7,
}


def _merge_status(cur: str, nxt: str) -> str:
    """Fail-closed status lattice merge (`FAILED > TIMEOUT > UNKNOWN > UNSUPPORTED > UNAVAILABLE > PROVED`)."""
    return nxt if _STATUS_SEVERITY.get(nxt, 99) > _STATUS_SEVERITY.get(cur, 99) else cur


def _import_z3() -> Any | None:
    """Lazily imports `z3`, returning `None` when `z3-solver` is not installed."""
    try:
        import z3  # type: ignore[import-untyped]

        return z3
    except ImportError:
        return None


def _check_solver(solver: Any, timeout_ms: int) -> tuple[str, Any | None, str | None]:
    """Runs Z3 with an explicit timeout and classifies UNKNOWN vs TIMEOUT fail-closed."""
    z3 = _import_z3()
    if z3 is None:
        return "UNAVAILABLE", None, "z3-solver is not installed"
    solver.set("timeout", int(timeout_ms))
    solver.set("random_seed", 0)
    res = solver.check()
    if res == z3.unsat:
        return "UNSAT", None, None
    if res == z3.sat:
        return "SAT", solver.model(), None
    reason = str(solver.reason_unknown() or "unknown")
    low = reason.lower()
    if "timeout" in low or "canceled" in low or "cancelled" in low or "resource" in low:
        return "TIMEOUT", None, reason
    return "UNKNOWN", None, reason


def _model_to_int_dict(model: Any, vars_map: Mapping[str, Any]) -> dict[str, int]:
    """Extracts concrete Python integers from a Z3 model for named BitVec/Int variables."""
    z3 = _import_z3()
    out: dict[str, int] = {}
    if model is None or z3 is None:
        return out
    for name, expr in vars_map.items():
        val = model.eval(expr, model_completion=True)
        if z3.is_bv_value(val):
            out[name] = int(val.as_long())
        elif z3.is_int_value(val):
            out[name] = int(val.as_long())
        elif z3.is_bool(val):
            out[name] = 1 if z3.is_true(val) else 0
    return out


def _check_obligations_batch(
    z3: Any,
    base_pre: Sequence[Any],
    obligations: Sequence[ProofObligation],
    *,
    timeout_ms: int,
    witness_vars: Mapping[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Discharges a batch of obligations sharing `base_pre` in Z3.

    Sound batching: checks `base_pre ∧ Not(And(obs))` first. If UNSAT, every individual
    obligation is mathematically proved. If SAT/TIMEOUT/UNKNOWN, isolates each obligation
    individually to pinpoint failures or concrete counterexamples.
    """
    if not obligations:
        return "PROVED", [], []

    proved_entries: list[dict[str, Any]] = []
    counterexamples: list[dict[str, Any]] = []
    overall = "PROVED"

    def _make_batch_solver(query_kind: str) -> Any:
        if query_kind == "int":
            return z3.OrElse(
                z3.TryFor(z3.Then("simplify", "solve-eqs", "smt"), 1000),
                z3.Tactic("default"),
            ).solver()
        return z3.Solver()

    def _dedup_conjuncts(obs: Sequence[ProofObligation]) -> Any:
        atoms: list[Any] = []
        seen: set[int] = set()
        for o in obs:
            children = o.expr.children() if z3.is_and(o.expr) else [o.expr]
            for a in children:
                aid = a.get_id()
                if aid not in seen:
                    seen.add(aid)
                    atoms.append(a)
        return z3.And(*atoms) if len(atoms) > 1 else (atoms[0] if atoms else z3.BoolVal(True))

    def _run_one(ob: ProofObligation) -> str:
        t_ob = time.perf_counter()
        s = z3.Solver()
        s.add(*base_pre)
        if ob.extra_pre:
            s.add(*ob.extra_pre)
        s.add(z3.Not(ob.expr))
        status, model, reason = _check_solver(s, timeout_ms)
        dt = round((time.perf_counter() - t_ob) * 1000.0, 3)
        if status == "UNSAT":
            proved_entries.append(
                {
                    "id": ob.id,
                    "domain": ob.domain,
                    "statement": ob.statement,
                    "status": "PROVED",
                    "backend": ob.backend,
                    "theorem_or_query": f"pre ∧ ¬({ob.id}) == UNSAT",
                    "elapsed_ms": dt,
                }
            )
            return "PROVED"
        if status == "SAT":
            wvars = dict(witness_vars)
            wvars.update(ob.witness_vars)
            cx = {
                "obligation_id": ob.id,
                "statement": ob.statement,
                "solver_status": "SAT",
                "model": _model_to_int_dict(model, wvars),
            }
            counterexamples.append(cx)
            proved_entries.append(
                {
                    "id": ob.id,
                    "domain": ob.domain,
                    "statement": ob.statement,
                    "status": "FAILED",
                    "backend": ob.backend,
                    "theorem_or_query": f"pre ∧ ¬({ob.id}) == SAT",
                    "elapsed_ms": dt,
                }
            )
            return "FAILED"
        proved_entries.append(
            {
                "id": ob.id,
                "domain": ob.domain,
                "statement": ob.statement,
                "status": status,
                "backend": ob.backend,
                "theorem_or_query": f"{status}: {reason}",
                "elapsed_ms": dt,
            }
        )
        return status

    # Group all obligations by `(batch_group, extra_pre)` so independent nonlinear spaces
    # (e.g. A, B, C tensor bounds) are never coupled into one monolithic query.
    groups: dict[tuple[str, tuple[str, ...]], list[ProofObligation]] = {}
    for ob in obligations:
        key = (ob.batch_group, tuple(e.sexpr() for e in ob.extra_pre))
        groups.setdefault(key, []).append(ob)

    # Anti-vacuity check per distinct `(base_pre + extra_pre)` group BEFORE discharging obligations!
    checked_pre_groups: set[tuple[str, ...]] = set()
    for (_, extra_key), obs in groups.items():
        if extra_key not in checked_pre_groups:
            checked_pre_groups.add(extra_key)
            s_pre = _make_batch_solver(obs[0].query_kind)
            s_pre.add(*base_pre)
            if obs[0].extra_pre:
                s_pre.add(*obs[0].extra_pre)
            pre_st, _, pre_reason = _check_solver(s_pre, timeout_ms)
            if pre_st != "SAT":
                fail_st = "FAILED" if pre_st == "UNSAT" else pre_st
                overall = _merge_status(overall, fail_st)
                counterexamples.append(
                    {
                        "kind": "vacuous_group_preconditions",
                        "batch_group": obs[0].batch_group,
                        "solver_status": pre_st,
                        "message": f"preconditions for group '{obs[0].batch_group}' are {pre_st} ({pre_reason})",
                    }
                )
                for ob in obs:
                    proved_entries.append(
                        {
                            "id": ob.id,
                            "domain": ob.domain,
                            "statement": ob.statement,
                            "status": fail_st,
                            "backend": ob.backend,
                            "theorem_or_query": f"vacuous group preconditions ({pre_st})",
                            "elapsed_ms": 0.0,
                        }
                    )
                continue

        t_g = time.perf_counter()
        s = _make_batch_solver(obs[0].query_kind)
        s.add(*base_pre)
        if obs[0].extra_pre:
            s.add(*obs[0].extra_pre)
        s.add(z3.Not(_dedup_conjuncts(obs)))
        status, _, _ = _check_solver(s, timeout_ms)
        dt_g = round((time.perf_counter() - t_g) * 1000.0, 3)
        if status == "UNSAT":
            per_ms = round(dt_g / max(1, len(obs)), 3)
            for ob in obs:
                proved_entries.append(
                    {
                        "id": ob.id,
                        "domain": ob.domain,
                        "statement": ob.statement,
                        "status": "PROVED",
                        "backend": ob.backend,
                        "theorem_or_query": f"batched pre ∧ ¬({ob.id}) == UNSAT",
                        "elapsed_ms": per_ms,
                    }
                )
        else:
            for ob in obs:
                overall = _merge_status(overall, _run_one(ob))

    return overall, proved_entries, counterexamples
