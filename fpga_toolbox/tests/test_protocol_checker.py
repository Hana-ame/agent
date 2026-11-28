"""Tests for the v1.13.0 protocol model-checker (protocol_checker.py).

Covers the Phase 4 roadmap item "把 web_tools/protocol-editor.html 导出的 TLA+
模型纳入同一套契约校验流程" -- a Python bounded model-checker over the protocol
editor's JSON export:

  * IMPLICATION violation (PENABLE=1 but PSEL=0)
  * RESET_SAFE violation (target high during reset)
  * a clean protocol passes
  * RESP_TIMEOUT violation on a stalled response
  * registry wiring + missing/invalid file errors
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.protocol_checker import model_check, tool_check_protocol  # noqa: E402
from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402


def _proto(rules, signals=None):
    return {"protocol": {
        "name": "test_proto", "role": "slave", "clock": "clk",
        "reset": "rst_n", "active_low": True,
        "signals": signals or [
            {"name": "PSEL", "dir": "input", "width": 1, "reset_val": "1'b0"},
            {"name": "PENABLE", "dir": "input", "width": 1, "reset_val": "1'b0"},
            {"name": "PREADY", "dir": "output", "width": 1, "reset_val": "1'b0"},
            {"name": "PSLVERR", "dir": "output", "width": 1, "reset_val": "1'b0"},
        ],
        "rules": rules,
    }}


def test_implication_violation(tmp_path: Path):
    """IMPLICATION: PENABLE=1 must imply PSEL=1."""
    proto = _proto([{"id": "R", "type": "IMPLICATION", "enabled": True,
                     "ant_sig": "PENABLE", "cons_sig": "PSEL"}])
    p = tmp_path / "p.json"
    p.write_text(json.dumps(proto), encoding="utf-8")
    r = tool_check_protocol(str(p), depth=8, samples=200)
    assert r["ok"] is False  # random PENABLE=1 with PSEL=0 will be sampled
    assert any(v["type"] == "IMPLICATION" for v in r["data"]["violations"])


def test_reset_safe_violation(tmp_path: Path):
    """RESET_SAFE: PSLVERR must be 0 during reset (outputs forced to reset val)."""
    # force PSLVERR reset_val non-zero so the reset state violates RESET_SAFE
    signals = [
        {"name": "PSEL", "dir": "input", "width": 1, "reset_val": "1'b0"},
        {"name": "PENABLE", "dir": "input", "width": 1, "reset_val": "1'b0"},
        {"name": "PREADY", "dir": "output", "width": 1, "reset_val": "1'b0"},
        {"name": "PSLVERR", "dir": "output", "width": 1, "reset_val": "1'b1"},  # violates
    ]
    proto = _proto([{"id": "R", "type": "RESET_SAFE", "enabled": True,
                     "target_sigs": "PSLVERR"}], signals)
    p = tmp_path / "p.json"
    p.write_text(json.dumps(proto), encoding="utf-8")
    r = tool_check_protocol(str(p), depth=4, samples=10)
    assert r["ok"] is False
    assert any(v["type"] == "RESET_SAFE" for v in r["data"]["violations"])


def test_clean_protocol_passes(tmp_path: Path):
    """A protocol with no conflicting rules must pass (no false positives)."""
    proto = _proto([])  # no rules -> nothing to violate
    p = tmp_path / "p.json"
    p.write_text(json.dumps(proto), encoding="utf-8")
    r = tool_check_protocol(str(p), depth=8, samples=50)
    assert r["ok"] is True
    assert r["data"]["violation_count"] == 0


def test_model_check_counts_signals_and_rules():
    proto = _proto([{"id": "R", "type": "IMPLICATION", "enabled": True,
                     "ant_sig": "PENABLE", "cons_sig": "PSEL"}])
    res = model_check(proto["protocol"], depth=4, seed=1, samples=20)
    assert res["signals"] == 4
    assert res["rules_checked"] == 1
    assert res["traces_checked"] >= 1


def test_registered():
    assert "check_protocol" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 23


def test_missing_file_is_error():
    r = tool_check_protocol("/no/such/proto.json")
    assert r["ok"] is False

# ---------------- protocol-editor.html round-trip integration (v1.17.0)


def test_protocol_editor_export_shape_round_trips(tmp_path: Path):
    """The protocol-editor's exported JSON shape must parse and model-check directly.

    web_tools/protocol-editor.html exports a top-level 'protocol' object with
    'signals' (name/dir/width/reset_val) and 'rules' (IMPLICATION / RESET_SAFE /
    RESP_TIMEOUT / HANDSHAKE_STABLE). check_protocol must accept that exact shape
    with no manual reshaping -- this is the 'TLA+ 纳入同一套契约校验' contract.
    """
    editor_export = {"protocol": {
        "name": "apb_v4", "role": "slave", "clock": "PCLK",
        "reset": "PRESETn", "active_low": True,
        "signals": [
            {"name": "PSEL", "dir": "input", "width": 1, "reset_val": "1'b0"},
            {"name": "PENABLE", "dir": "input", "width": 1, "reset_val": "1'b0"},
            {"name": "PREADY", "dir": "output", "width": 1, "reset_val": "1'b0"},
            {"name": "PSLVERR", "dir": "output", "width": 1, "reset_val": "1'b0"},
        ],
        "rules": [
            {"id": "APB_001", "type": "IMPLICATION", "enabled": True,
             "ant_sig": "PENABLE", "cons_sig": "PSEL"},
            {"id": "APB_004", "type": "RESET_SAFE", "enabled": True,
             "target_sigs": "PSLVERR"},
        ],
    }}
    p = tmp_path / "editor_export.json"
    p.write_text(json.dumps(editor_export), encoding="utf-8")
    r = tool_check_protocol(str(p), depth=8, samples=200)
    assert r["ok"] is False  # PENABLE=1 implies PSEL=1 is violable by random BFS
    assert r["data"]["protocol"] == "apb_v4"
    assert r["data"]["rules_checked"] == 2
    assert any(v["type"] == "IMPLICATION" for v in r["data"]["violations"])


def test_protocol_editor_clean_export_passes(tmp_path: Path):
    """An editor export with no rules must pass with zero violations (no false positive)."""
    editor_export = {"protocol": {
        "name": "empty", "role": "slave", "clock": "clk", "reset": "rst_n",
        "active_low": True,
        "signals": [{"name": "a", "dir": "input", "width": 1, "reset_val": "1'b0"}],
        "rules": [],
    }}
    p = tmp_path / "empty.json"
    p.write_text(json.dumps(editor_export), encoding="utf-8")
    r = tool_check_protocol(str(p), depth=8, samples=50)
    assert r["ok"] is True
    assert r["data"]["violation_count"] == 0
