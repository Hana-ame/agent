"""Verification Sign-off Report / Requirements Traceability Matrix (v1.5.0).

Closes the Phase 4 roadmap item "自动生成可审计的 Verification Sign-off 报告
（需求追踪矩阵 RTM：每条规格条文 → 对应测试/断言/覆盖率/变异证据）".

A sign-off is not a single tool result -- it is the *aggregation* of independent
evidence into one auditable bundle that answers, for each requirement: "what test
covers it, what assertion guards it, how much coverage, what mutation score, and
did every gate pass?" This tool merges the JSON artifacts the other tools already
emit into that bundle and applies a go/no-go decision:

  * ``coverage_gate``  result  -> line/toggle/branch coverage + gate status
  * ``run_mutation``   result  -> mutation score
  * ``normalize_sim_result``   -> suite identity / VerificationReport
  * ``audit_assertions``       -> no weakened/deleted assertions
  * an optional requirements list -> the RTM rows

Go/no-go is fail-closed: a missing evidence artifact is a **gap**, never an
implicit pass -- the same anti-silent-pass contract the rest of the toolbox uses.

Zero external dependency; consumes JSON files the toolbox tools write.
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


def _load_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _gate_status(value: Dict[str, Any]) -> Optional[bool]:
    for key in ("passed", "ok"):
        if key in value and isinstance(value[key], bool):
            return value[key]
    return None


def build_signoff(
    requirements: List[Dict[str, Any]],
    evidence: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Build RTM rows mapping each requirement to its evidence + a go/no-go gate."""
    cov = evidence.get("coverage", {})
    mut = evidence.get("mutation", {})
    sim = evidence.get("simulation", {})
    audit = evidence.get("assertion_audit", {})
    protocol = evidence.get("protocol_model_check", {})

    cov_metrics = cov.get("metrics", cov.get("summary", {}))
    mutation_score = mut.get("mutation_score") or mut.get("data", {}).get("mutation_score")
    sim_ok = sim.get("ok")
    audit_ok = audit.get("passed") or audit.get("ok")
    # Protocol model-checker (TLA+/Mini-TLC equivalent) is optional evidence: it is
    # only required when the caller supplied a protocol_json artifact. When absent
    # it is simply "not run", which does NOT block sign-off -- unlike coverage/
    # mutation/simulation/audit, which are always required.
    protocol_supplied = bool(protocol)
    if protocol_supplied:
        # Respect an explicit False -- `or` would treat it as missing.
        protocol_ok = protocol.get("passed", protocol.get("ok"))
    else:
        protocol_ok = None

    rows: List[Dict[str, Any]] = []
    gaps: List[str] = []
    for req in requirements:
        rid = req.get("id", "?")
        cov_ids = req.get("coverage_ids", [])
        # Requirement-specific coverage rollup (best effort: overall gate status).
        cov_status = _gate_status(cov)
        mut_ok = mutation_score is not None and mutation_score >= float(req.get("min_mutation_score", 0))
        linked_tests = req.get("tests", [])

        evidence_ok = (cov_status is True) and bool(mut_ok) and (sim_ok is True) and bool(audit_ok)
        if protocol_supplied and not protocol_ok:
            evidence_ok = False
        missing: List[str] = []
        if cov_status is None:
            missing.append("coverage")
        if mutation_score is None:
            missing.append("mutation")
        if sim_ok is None:
            missing.append("simulation")
        if audit_ok is None:
            missing.append("assertion_audit")
        gaps.extend(f"{rid}: missing {m}" for m in missing)

        rows.append({
            "requirement": rid,
            "description": req.get("description", ""),
            "coverage_ids": cov_ids,
            "tests": linked_tests,
            "coverage_status": cov_status,
            "mutation_score": mutation_score,
            "simulation_ok": sim_ok,
            "assertion_audit_ok": audit_ok,
            "protocol_model_check_ok": protocol_ok,
            "evidence_complete": not missing,
            "evidence_missing": missing,
            "signoff": "PASS" if (evidence_ok) else ("GAP" if missing else "FAIL"),
        })

    signed = all(r["signoff"] == "PASS" for r in rows) and bool(rows)
    return {
        "requirements": requirements,
        "rtm": rows,
        "gaps": gaps,
        "evidence": {
            "coverage": {"status": _gate_status(cov), "metrics": cov_metrics},
            "mutation": {"score": mutation_score},
            "simulation": {"ok": sim_ok},
            "assertion_audit": {"ok": audit_ok},
            "protocol_model_check": {"supplied": protocol_supplied, "ok": protocol_ok},
        },
        "signed_off": signed,
        "decision": "GO" if signed else "NO-GO",
    }


def tool_signoff_report(
    requirements: str,
    coverage_json: Optional[str] = None,
    mutation_json: Optional[str] = None,
    simulation_json: Optional[str] = None,
    assertion_audit_json: Optional[str] = None,
    protocol_json: Optional[str] = None,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate evidence into an auditable sign-off report / RTM."""
    rp = Path(requirements)
    if not rp.is_file():
        return err_result("signoff_report", f"Requirements file not found: {requirements}")
    try:
        raw = json.loads(rp.read_text(encoding="utf-8"))
    except Exception as exc:
        return err_result("signoff_report", f"Invalid requirements JSON: {exc}")
    reqs = raw.get("requirements", raw) if isinstance(raw, dict) else raw
    if not isinstance(reqs, list):
        return err_result("signoff_report", "Requirements must be a list (or {requirements:[...]}).")

    evidence = {
        "coverage": _load_json(coverage_json) if coverage_json else {},
        "mutation": _load_json(mutation_json) if mutation_json else {},
        "simulation": _load_json(simulation_json) if simulation_json else {},
        "assertion_audit": _load_json(assertion_audit_json) if assertion_audit_json else {},
        "protocol_model_check": _load_json(protocol_json) if protocol_json else {},
    }

    report = build_signoff(reqs, evidence)
    data = {
        "requirements_file": str(rp.resolve()),
        "decision": report["decision"],
        "signed_off": report["signed_off"],
        "requirement_count": len(reqs),
        "rtm": report["rtm"],
        "gaps": report["gaps"],
        "evidence_summary": report["evidence"],
    }
    diagnostics = [
        {"severity": "ERROR", "code": "E070", "path": g.split(":")[0], "message": g}
        for g in report["gaps"]
    ]
    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_json"] = str(op.resolve())

    if not report["signed_off"]:
        return err_result(
            "signoff_report",
            f"Sign-off NO-GO: {len(report['gaps'])} evidence gap(s)/failure(s) across "
            f"{len(reqs)} requirement(s).",
            data=data, diagnostics=diagnostics,
        )
    return ok_result("signoff_report", data)


if __name__ == "__main__":
    import sys
    from .cli import run_single_tool
    sys.exit(run_single_tool("signoff_report"))