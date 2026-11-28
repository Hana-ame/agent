"""Tests for the v1.14.0 cross-version QoR regression comparison (qor_compare.py).

Covers the v1.0.0+ roadmap item "跨版本 QoR 回归对比":

  * overall-status flip PASS -> FAIL
  * pass-rate drop
  * coverage / mutation-score drop and floor violations
  * no-change -> NO-REGRESSION (no false positive)
  * missing report -> loud error
  * registry wiring
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.qor_compare import tool_compare_qor  # noqa: E402
from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402


def _report(status="PASS", pass_rate=1.0, cov=95.0, mut=90.0):
    return {
        "overall_status": status,
        "summary": {"pass_rate": pass_rate},
        "coverage_summary": {"percent": cov},
        "mutation_summary": {"mutation_score": mut},
    }


def _write(tmp_path: Path, name: str, obj) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_status_flip_is_regression(tmp_path: Path):
    b = _write(tmp_path, "b.json", _report("PASS"))
    c = _write(tmp_path, "c.json", _report("FAIL"))
    r = tool_compare_qor(str(b), str(c))
    assert r["ok"] is False
    assert r["data"]["decision"] == "REGRESSION"
    assert any(x["code"] == "Q001" for x in r["data"]["regressions"])


def test_pass_rate_drop_is_regression(tmp_path: Path):
    b = _write(tmp_path, "b.json", _report(pass_rate=1.0))
    c = _write(tmp_path, "c.json", _report(pass_rate=0.8))
    r = tool_compare_qor(str(b), str(c))
    assert r["ok"] is False
    assert any(x["code"] == "Q002" for x in r["data"]["regressions"])


def test_coverage_and_mutation_drop(tmp_path: Path):
    b = _write(tmp_path, "b.json", _report(cov=95.0, mut=90.0))
    c = _write(tmp_path, "c.json", _report(cov=85.0, mut=75.0))
    r = tool_compare_qor(str(b), str(c))
    codes = {x["code"] for x in r["data"]["regressions"]}
    assert {"Q004", "Q006"} <= codes


def test_floor_violation(tmp_path: Path):
    b = _write(tmp_path, "b.json", _report(cov=90.0, mut=90.0))
    c = _write(tmp_path, "c.json", _report(cov=85.0, mut=85.0))
    r = tool_compare_qor(str(b), str(c), cov_floor=90.0, mut_floor=90.0)
    codes = {x["code"] for x in r["data"]["regressions"]}
    assert {"Q005", "Q007"} <= codes


def test_no_change_is_no_regression(tmp_path: Path):
    b = _write(tmp_path, "b.json", _report())
    c = _write(tmp_path, "c.json", _report())
    r = tool_compare_qor(str(b), str(c))
    assert r["ok"] is True
    assert r["data"]["decision"] == "NO-REGRESSION"
    assert r["data"]["regression_count"] == 0


def test_missing_report_is_error(tmp_path: Path):
    b = _write(tmp_path, "b.json", _report())
    r = tool_compare_qor(str(b), str(tmp_path / "nope.json"))
    assert r["ok"] is False


def test_registered():
    assert "compare_qor" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 24