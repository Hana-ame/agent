"""Tests for the v0.9.0 coverage_gate tool.

Covers the roadmap item "Verilator --coverage result parsing + minimum-coverage
gate" -- closing the native coverage loop:

  * parsing coverage.dat (per-point records) and coverage.txt (percent summary)
  * parsing annotated per-source *.cov files
  * minimum-coverage gating: pass at/above threshold, fail below, MISSING on absent
  * fail-loud semantics (never silently pass when a metric cannot be verified)
  * registry wiring + call_tool dispatch
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.coverage_gate import (  # noqa: E402
    _parse_coverage_dat,
    _parse_coverage_txt,
    _parse_source_cov,
    tool_coverage_gate,
)
from fpga_toolbox.registry import TOOL_REGISTRY, call_tool  # noqa: E402


COVERAGE_DAT = """\
# Verilator coverage
page=Line point=10 hits=5 per_instance=1
page=Line point=11 hits=0 per_instance=1
page=Line point=12 hits=3 per_instance=1
page=Line point=13 hits=0 per_instance=1
page=Toggle point=20 hits=8 per_instance=1
page=Toggle point=21 hits=2 per_instance=1
page=Toggle point=22 hits=0 per_instance=1
page=Branch point=30 hits=4 per_instance=1
page=Branch point=31 hits=0 per_instance=1
"""

COVERAGE_TXT = """\
Some header noise
Lines: 8 of 10 covered
Toggle: 9 of 10 covered
Branch: 5 of 8 covered
Coverage Summary:
  Line Coverage: 80.000 %
  Toggle Coverage: 90.000 %
  Branch Coverage: 62.500 %
"""

SOURCE_COV = """\
module m;
// 100:Line
// !0:Line
// 5:Branch
// !0:Branch
// 7:Toggle
endmodule
"""


def _write(p: Path, name: str, text: str) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    f = p / name
    f.write_text(text, encoding="utf-8")
    return f


# ------------------------------------------------------------- parsing units


def test_parse_coverage_dat_counts():
    m = _parse_coverage_dat(COVERAGE_DAT)
    assert m["line"]["total"] == 4 and m["line"]["covered"] == 2
    assert m["toggle"]["total"] == 3 and m["toggle"]["covered"] == 2
    assert m["branch"]["total"] == 2 and m["branch"]["covered"] == 1


def test_parse_coverage_txt_percent_and_counts():
    m = _parse_coverage_txt(COVERAGE_TXT)
    assert m["line"]["percent"] == 80.0
    assert m["toggle"]["percent"] == 90.0
    assert m["branch"]["covered"] == 5 and m["branch"]["total"] == 8


def test_parse_source_cov_markers():
    m = _parse_source_cov(SOURCE_COV)
    assert m["line"]["total"] == 2 and m["line"]["covered"] == 1
    assert m["branch"]["total"] == 2 and m["branch"]["covered"] == 1


# ------------------------------------------------------------------ gating


def test_gate_passes_above_threshold(tmp_path: Path):
    d = tmp_path / "cov"
    _write(d, "coverage.txt", COVERAGE_TXT)
    r = tool_coverage_gate(str(d), min_line=70.0, min_toggle=85.0, min_branch=60.0)
    assert r["ok"], r.get("error")
    assert r["data"]["passed"] is True


def test_gate_fails_below_threshold(tmp_path: Path):
    d = tmp_path / "cov"
    _write(d, "coverage.txt", COVERAGE_TXT)  # line=80 branch=62.5
    r = tool_coverage_gate(str(d), min_line=90.0, min_branch=70.0)
    assert r["ok"] is False
    codes = {c["code"] for c in r["diagnostics"]}
    assert "E041" in codes
    # both line and branch flagged
    assert r["data"]["failure_count"] == 2


def test_gate_fails_loudly_on_missing_metric(tmp_path: Path):
    """A requested metric absent from the report must FAIL, never silently pass."""
    d = tmp_path / "cov"
    # coverage.txt has line/toggle/branch but no FSM
    _write(d, "coverage.txt", COVERAGE_TXT)
    r = tool_coverage_gate(str(d), min_line=50.0, min_fsm=70.0)
    assert r["ok"] is False
    codes = {c["code"] for c in r["diagnostics"]}
    assert "E040" in codes  # MISSING, fail loud
    assert r["data"]["summary"]["fsm"]["status"] == "MISSING"


def test_no_artifacts_is_error(tmp_path: Path):
    d = tmp_path / "empty"
    d.mkdir()
    r = tool_coverage_gate(str(d))
    assert r["ok"] is False
    assert "No coverage artifacts" in (r.get("error") or "")


def test_coverage_dat_from_file_direct(tmp_path: Path):
    f = _write(tmp_path, "coverage.dat", COVERAGE_DAT)
    r = tool_coverage_gate(str(f), min_line=40.0, min_toggle=60.0, min_branch=40.0)
    assert r["ok"], r.get("error")


# ------------------------------------------------------------------ wiring


def test_registered_and_dispatch(tmp_path: Path):
    assert "coverage_gate" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 15
    d = tmp_path / "cov"
    _write(d, "coverage.txt", COVERAGE_TXT)
    r = call_tool("coverage_gate", {"coverage_path": str(d), "min_line": 70.0})
    assert r["tool"] == "coverage_gate"


def test_out_json_written(tmp_path: Path):
    d = tmp_path / "cov"
    _write(d, "coverage.txt", COVERAGE_TXT)
    out = tmp_path / "gate.json"
    # COVERAGE_TXT has branch=62.5%; set thresholds the fixture can meet.
    r = tool_coverage_gate(str(d), min_line=70.0, min_toggle=85.0, min_branch=60.0, out_json=str(out))
    assert r["ok"] and out.is_file(), r.get("error")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
