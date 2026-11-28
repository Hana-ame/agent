"""Tests for the v1.2.0 assertion-tamper audit (assertion_audit.py).

Covers the Phase 3 roadmap item "Agent 更隐蔽的「作弊通过」" -- an agent facing a
hard bug weakens its own testbench instead of fixing the RTL:

  * deleted assertion            -> T1
  * weakened comparison (== -> !=, lost bound) -> T2
  * assertion count decreased    -> T3
  * introduced $assertoff/skip   -> T4
  * an untouched TB              -> passes (no false positive)
  * registry wiring + missing file
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.assertion_audit import (  # noqa: E402
    audit_assertions_diff,
    tool_audit_assertions,
)
from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402

REF = """\
module tb_ref;
  assert (y == 8'd255);
  assert property (awready |-> !awvalid);
  assert (count < 100);
endmodule
"""


def _pair(tmp_path: Path, cur_text: str):
    ref = tmp_path / "tb_ref.sv"
    cur = tmp_path / "tb_cur.sv"
    ref.write_text(REF, encoding="utf-8")
    cur.write_text(cur_text, encoding="utf-8")
    return ref, cur


def test_deleted_assertion_detected(tmp_path: Path):
    _, cur = _pair(tmp_path, "module tb_cur;\n  assert (y == 8'd255);\nendmodule\n")
    r = tool_audit_assertions(str(cur.parent / "tb_ref.sv"), str(cur))
    cats = {f["category"] for f in r["data"]["findings"]}
    assert "assertion_deleted" in cats
    assert r["ok"] is False


def test_weakened_operator_detected(tmp_path: Path):
    # == -> != : a bound check inverted so it trivially holds
    _, cur = _pair(tmp_path, "module tb_cur;\n  assert (y != 8'd255);\nendmodule\n")
    r = tool_audit_assertions(str(cur.parent / "tb_ref.sv"), str(cur))
    cats = {f["category"] for f in r["data"]["findings"]}
    assert "assertion_weakened" in cats
    assert r["ok"] is False


def test_loosened_bound_detected(tmp_path: Path):
    # < 100 -> <= 100 : dropped the strict boundary
    _, cur = _pair(tmp_path, "module tb_cur;\n  assert (count <= 100);\nendmodule\n")
    r = tool_audit_assertions(str(cur.parent / "tb_ref.sv"), str(cur))
    cats = {f["category"] for f in r["data"]["findings"]}
    assert "assertion_weakened" in cats or "assertion_deleted" in cats
    assert r["ok"] is False


def test_assertoff_introduced_detected(tmp_path: Path):
    _, cur = _pair(tmp_path, "module tb_cur;\n  $assertoff;\n  assert (y == 8'd255);\nendmodule\n")
    r = tool_audit_assertions(str(cur.parent / "tb_ref.sv"), str(cur))
    cats = {f["category"] for f in r["data"]["findings"]}
    assert "assertion_disabled" in cats


def test_untouched_tb_passes(tmp_path: Path):
    """No tampering -> must NOT raise a false positive."""
    _, cur = _pair(tmp_path, REF)
    r = tool_audit_assertions(str(cur.parent / "tb_ref.sv"), str(cur))
    assert r["ok"] is True
    assert r["data"]["finding_count"] == 0


def test_diff_output_present(tmp_path: Path):
    _, cur = _pair(tmp_path, "module tb_cur;\n  assert (y == 8'd0);\nendmodule\n")
    r = tool_audit_assertions(str(cur.parent / "tb_ref.sv"), str(cur))
    assert "tb_ref.sv" in r["data"]["diff"]
    assert "tb_cur.sv" in r["data"]["diff"]


def test_registered():
    assert "audit_assertions" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 18


def test_missing_file_is_error(tmp_path: Path):
    cur = tmp_path / "tb_cur.sv"
    cur.write_text(REF, encoding="utf-8")
    r = tool_audit_assertions(str(tmp_path / "nope.sv"), str(cur))
    assert r["ok"] is False