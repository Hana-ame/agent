"""Cross-version QoR regression comparison (v1.14.0).

Closes the v1.0.0+ roadmap item "跨版本 QoR 回归对比": given two
``normalize_sim_result`` VerificationReports (or coverage/mutation artifacts) -- a
*baseline* (e.g. last known-good commit) and a *current* run -- diff them and flag
every quality-of-result regression:

  * overall status flip   PASS -> FAIL
  * pass-rate drop        (e.g. 0.95 -> 0.80)
  * new failing checks    (checks that passed in baseline now fail)
  * coverage drop         (line/toggle/branch below baseline or below a floor)
  * mutation-score drop   (below baseline or below a floor)

Fail-closed: a missing current artifact is a gap, never an implicit pass. Pure
Python; consumes JSON the toolbox already writes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


def _load(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _pass_rate(report: Dict[str, Any]) -> Optional[float]:
    summary = report.get("summary") or {}
    if "pass_rate" in summary:
        return float(summary["pass_rate"])
    if report.get("overall_status"):
        return 1.0 if report["overall_status"] == "PASS" else 0.0
    return None


def _coverage_pct(cov: Dict[str, Any]) -> Optional[float]:
    if not cov:
        return None
    if "percent" in cov:
        return float(cov["percent"])
    metrics = cov.get("metrics") or {}
    pcts = [m["percent"] for m in metrics.values() if isinstance(m, dict) and m.get("percent") is not None]
    return round(sum(pcts) / len(pcts), 3) if pcts else None


def _mutation_score(mut: Dict[str, Any]) -> Optional[float]:
    if not mut:
        return None
    for key in ("mutation_score", "score"):
        if key in mut:
            return float(mut[key])
    data = mut.get("data") or {}
    if "mutation_score" in data:
        return float(data["mutation_score"])
    return None


def _failing_checks(report: Dict[str, Any]) -> List[str]:
    return [c.get("rule_id") or c.get("name") or c.get("id", "?")
            for c in report.get("failed_rules", []) or []]


def compare_qor(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    cov_floor: Optional[float],
    mut_floor: Optional[float],
) -> Dict[str, Any]:
    """Diff baseline vs current QoR and return regressions + a pass/fail verdict."""
    regressions: List[Dict[str, Any]] = []

    # --- overall status flip ---
    b_status = baseline.get("overall_status")
    c_status = current.get("overall_status")
    if b_status and c_status and b_status != c_status:
        regressions.append({
            "severity": "ERROR", "code": "Q001", "category": "overall_status",
            "message": f"Overall status flipped {b_status} -> {c_status}.",
        })

    # --- pass-rate drop ---
    b_rate, c_rate = _pass_rate(baseline), _pass_rate(current)
    if b_rate is not None and c_rate is not None and c_rate < b_rate:
        regressions.append({
            "severity": "ERROR", "code": "Q002", "category": "pass_rate",
            "message": f"Pass rate dropped {b_rate} -> {c_rate}.",
        })

    # --- new failing checks ---
    b_failed = set(_failing_checks(baseline))
    c_failed = set(_failing_checks(current))
    new_failures = sorted(c_failed - b_failed)
    if new_failures:
        regressions.append({
            "severity": "ERROR", "code": "Q003", "category": "new_failures",
            "message": f"New failing check(s): {', '.join(new_failures)}.",
        })

    # --- coverage drop / floor ---
    b_cov = _coverage_pct(baseline.get("coverage_summary") or {})
    c_cov = _coverage_pct(current.get("coverage_summary") or {})
    if b_cov is not None and c_cov is not None and c_cov < b_cov:
        regressions.append({
            "severity": "ERROR", "code": "Q004", "category": "coverage_regression",
            "message": f"Coverage dropped {b_cov}% -> {c_cov}%.",
        })
    if cov_floor is not None and c_cov is not None and c_cov < cov_floor:
        regressions.append({
            "severity": "ERROR", "code": "Q005", "category": "coverage_floor",
            "message": f"Coverage {c_cov}% below floor {cov_floor}%.",
        })

    # --- mutation score drop / floor ---
    b_mut = _mutation_score(baseline.get("mutation_summary") or {})
    c_mut = _mutation_score(current.get("mutation_summary") or {})
    if b_mut is not None and c_mut is not None and c_mut < b_mut:
        regressions.append({
            "severity": "ERROR", "code": "Q006", "category": "mutation_regression",
            "message": f"Mutation score dropped {b_mut}% -> {c_mut}%.",
        })
    if mut_floor is not None and c_mut is not None and c_mut < mut_floor:
        regressions.append({
            "severity": "ERROR", "code": "Q007", "category": "mutation_floor",
            "message": f"Mutation score {c_mut}% below floor {mut_floor}%.",
        })

    passed = not regressions
    return {
        "baseline": {"overall_status": b_status, "pass_rate": b_rate,
                     "coverage": b_cov, "mutation_score": b_mut},
        "current": {"overall_status": c_status, "pass_rate": c_rate,
                    "coverage": c_cov, "mutation_score": c_mut},
        "new_failures": new_failures,
        "regressions": regressions,
        "regression_count": len(regressions),
        "passed": passed,
        "decision": "NO-REGRESSION" if passed else "REGRESSION",
    }


def tool_compare_qor(
    baseline: str,
    current: str,
    cov_floor: Optional[float] = None,
    mut_floor: Optional[float] = None,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Diff a baseline vs current VerificationReport and flag QoR regressions."""
    try:
        if cov_floor is not None:
            cov_floor = float(cov_floor)
        if mut_floor is not None:
            mut_floor = float(mut_floor)
    except (TypeError, ValueError):
        return err_result("compare_qor", f"cov_floor/mut_floor must be numbers, got {cov_floor!r}/{mut_floor!r}")

    bp, cp = Path(baseline), Path(current)
    if not bp.is_file():
        return err_result("compare_qor", f"Baseline report not found: {baseline}")
    if not cp.is_file():
        return err_result("compare_qor", f"Current report not found: {current}")
    try:
        b = json.loads(bp.read_text(encoding="utf-8"))
        c = json.loads(cp.read_text(encoding="utf-8"))
    except Exception as exc:
        return err_result("compare_qor", f"Invalid report JSON: {exc}")

    result = compare_qor(b, c, cov_floor, mut_floor)
    data: Dict[str, Any] = {
        "baseline_report": str(bp.resolve()),
        "current_report": str(cp.resolve()),
        **result,
    }
    diagnostics = [
        {"severity": r["severity"], "code": r["code"], "path": "qor", "message": r["message"]}
        for r in result["regressions"]
    ]
    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_json"] = str(op.resolve())

    if not result["passed"]:
        return err_result("compare_qor",
                          f"QoR regression detected: {result['regression_count']} regression(s) "
                          f"vs baseline.",
                          data=data, diagnostics=diagnostics)
    return ok_result("compare_qor", data)


if __name__ == "__main__":
    import sys
    from .cli import run_single_tool
    sys.exit(run_single_tool("compare_qor"))