"""Tests for the v1.5.0 Verification Sign-off Report / RTM (signoff_report.py).

Covers the Phase 4 roadmap item "自动生成可审计的 Verification Sign-off 报告
（需求追踪矩阵 RTM）":

  * complete evidence        -> GO, signed_off=True, every RTM row PASS
  * missing evidence artifact -> GAP row + NO-GO (fail-closed, never implicit pass)
  * failed gate              -> FAIL row + NO-GO
  * invalid requirements JSON / missing file -> loud error
  * out_json written; registry wiring
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402
from fpga_toolbox.signoff_report import tool_signoff_report  # noqa: E402

REQS = {"requirements": [
    {"id": "R1", "description": "counter increments", "min_mutation_score": 80, "tests": ["t_cnt"]},
    {"id": "R2", "description": "err flags on overflow", "min_mutation_score": 80, "tests": ["t_err"]},
]}


def _write(tmp_path: Path, name: str, obj) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def _full_evidence(tmp_path: Path):
    cov = _write(tmp_path, "cov.json", {"passed": True, "metrics": {"line": {"percent": 95}}})
    mut = _write(tmp_path, "mut.json", {"mutation_score": 90})
    sim = _write(tmp_path, "sim.json", {"ok": True})
    aud = _write(tmp_path, "aud.json", {"passed": True})
    return str(cov), str(mut), str(sim), str(aud)


def test_complete_evidence_is_go(tmp_path: Path):
    reqs = _write(tmp_path, "reqs.json", REQS)
    cov, mut, sim, aud = _full_evidence(tmp_path)
    r = tool_signoff_report(str(reqs), cov, mut, sim, aud)
    assert r["ok"] is True
    assert r["data"]["decision"] == "GO"
    assert r["data"]["signed_off"] is True
    assert all(row["signoff"] == "PASS" for row in r["data"]["rtm"])


def test_missing_evidence_is_gap_nogo(tmp_path: Path):
    """A missing evidence artifact is a GAP -> NO-GO, never an implicit pass."""
    reqs = _write(tmp_path, "reqs.json", REQS)
    cov, _mut, sim, aud = _full_evidence(tmp_path)
    r = tool_signoff_report(str(reqs), cov, None, sim, aud)  # no mutation evidence
    assert r["ok"] is False
    assert r["data"]["decision"] == "NO-GO"
    assert any("mutation" in g for g in r["data"]["gaps"])
    assert all(row["signoff"] == "GAP" for row in r["data"]["rtm"])


def test_failed_gate_is_fail_nogo(tmp_path: Path):
    """A gate that ran and failed -> FAIL row, not GAP (all evidence present)."""
    reqs = _write(tmp_path, "reqs.json", REQS)
    cov = _write(tmp_path, "cov.json", {"passed": False})  # gate ran, failed
    mut = _write(tmp_path, "mut.json", {"mutation_score": 90})
    sim = _write(tmp_path, "sim.json", {"ok": True})
    aud = _write(tmp_path, "aud.json", {"passed": True})
    r = tool_signoff_report(str(reqs), str(cov), str(mut), str(sim), str(aud))
    assert r["ok"] is False
    assert r["data"]["decision"] == "NO-GO"
    assert all(row["signoff"] == "FAIL" for row in r["data"]["rtm"])


def test_out_json_written(tmp_path: Path):
    reqs = _write(tmp_path, "reqs.json", REQS)
    cov, mut, sim, aud = _full_evidence(tmp_path)
    out = tmp_path / "signoff.json"
    r = tool_signoff_report(str(reqs), cov, mut, sim, aud, out_json=str(out))
    assert r["ok"] is True and out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["decision"] == "GO"


def test_invalid_requirements_is_error(tmp_path: Path):
    bad = tmp_path / "reqs.json"
    bad.write_text("{not json", encoding="utf-8")
    r = tool_signoff_report(str(bad))
    assert r["ok"] is False


def test_missing_requirements_is_error():
    r = tool_signoff_report("/no/such/reqs.json")
    assert r["ok"] is False


def test_registered():
    assert "signoff_report" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 19

# ------------------------------------- protocol model-check gate (v1.16.0)


def test_protocol_model_check_gate_blocks_nogo(tmp_path: Path):
    """A FAILING protocol model-check must flip an otherwise-GO signoff to NO-GO."""
    reqs = _write(tmp_path, "reqs.json", REQS)
    cov, mut, sim, aud = _full_evidence(tmp_path)
    prot = _write(tmp_path, "proto.json", {"passed": False})  # TLA+/Mini-TLC violation
    r = tool_signoff_report(str(reqs), str(cov), str(mut), str(sim), str(aud), str(prot))
    assert r["ok"] is False
    assert r["data"]["decision"] == "NO-GO"
    assert r["data"]["rtm"][0]["protocol_model_check_ok"] is False


def test_protocol_model_check_pass_keeps_go(tmp_path: Path):
    reqs = _write(tmp_path, "reqs.json", REQS)
    cov, mut, sim, aud = _full_evidence(tmp_path)
    prot = _write(tmp_path, "proto.json", {"passed": True})
    r = tool_signoff_report(str(reqs), cov, mut, sim, aud, str(prot))
    assert r["ok"] is True
    assert r["data"]["decision"] == "GO"
    assert r["data"]["rtm"][0]["protocol_model_check_ok"] is True


def test_protocol_gate_optional_when_absent(tmp_path: Path):
    """Without a protocol artifact the gate simply isn't run (doesn't block)."""
    reqs = _write(tmp_path, "reqs.json", REQS)
    cov, mut, sim, aud = _full_evidence(tmp_path)
    r = tool_signoff_report(str(reqs), cov, mut, sim, aud)
    assert r["ok"] is True
    assert r["data"]["evidence_summary"]["protocol_model_check"]["supplied"] is False
