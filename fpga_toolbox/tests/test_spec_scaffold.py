"""Tests for the v1.8.0 register-spec scaffolding + validation (spec_scaffold.py).

Covers the Phase 4 pipeline entry point "建立机器可读的微架构规格中间层":

  * scaffolding a minimal register list into a complete valid regfile_spec
  * auto word-aligned offset assignment when offsets are omitted
  * reset derived from fields (the spec's own convention)
  * validation catches offset collisions, field overlap, out-of-range bits,
    bad access modes
  * emitted spec is valid JSON usable by downstream tools (golden model / CRV)
  * registry wiring
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402
from fpga_toolbox.spec_scaffold import _reset_from_fields, tool_scaffold_spec  # noqa: E402


def test_build_assigns_auto_offsets(tmp_path: Path):
    regs = [{"name": "A", "attr": "RW"}, {"name": "B", "attr": "RO"}]
    r = tool_scaffold_spec(regs, module="dut", data_width=32, out_spec=str(tmp_path / "s.json"))
    assert r["ok"] is True, r.get("error")
    spec = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    offs = [reg["offset"] for reg in spec["registers"]]
    assert offs == ["0x00", "0x04"]  # word-aligned auto assignment


def test_reset_derived_from_fields():
    fields = [
        {"name": "EN", "bits": "0", "access": "RW", "reset": 1},
        {"name": "MODE", "bits": "2:1", "access": "RW", "reset": 0b10},
    ]
    # EN=1 at bit0 -> bit0 set; MODE=0b10 at bits2:1 -> value 2 shifted left 1 = bit2 set
    assert _reset_from_fields(fields, 32) == 0b101


def test_field_overlap_detected():
    regs = [{"name": "R", "attr": "RW", "fields": [
        {"name": "A", "bits": "3:0", "access": "RW", "reset": 0},
        {"name": "B", "bits": "1:0", "access": "RW", "reset": 0},  # overlaps A
    ]}]
    r = tool_scaffold_spec(regs, module="dut", check_only=True)
    assert r["ok"] is False
    assert any("overlap" in e for e in r["data"]["errors"])


def test_offset_collision_detected():
    regs = [{"name": "A", "offset": "0x00"}, {"name": "B", "offset": "0x00"}]
    r = tool_scaffold_spec(regs, module="dut", check_only=True)
    assert r["ok"] is False
    assert any("collides" in e for e in r["data"]["errors"])


def test_out_of_range_bit_detected():
    regs = [{"name": "R", "attr": "RW", "fields": [
        {"name": "BIG", "bits": "40:32", "access": "RW", "reset": 0},  # > 32-bit
    ]}]
    r = tool_scaffold_spec(regs, module="dut", data_width=32, check_only=True)
    assert r["ok"] is False
    assert any("out of range" in e for e in r["data"]["errors"])


def test_bad_access_mode_detected():
    regs = [{"name": "R", "attr": "MAGIC"}]
    r = tool_scaffold_spec(regs, module="dut", check_only=True)
    assert r["ok"] is False
    assert any("MAGIC" in e for e in r["data"]["errors"])


def test_emitted_spec_feeds_downstream(tmp_path: Path):
    """The emitted spec must be consumable by gen_golden_model (the Phase 4 chain)."""
    regs = [
        {"name": "RO", "attr": "RO", "reset": "0xAA"},
        {"name": "RW", "attr": "RW", "fields": [{"name": "EN", "bits": "0", "access": "RW", "reset": 0}]},
    ]
    spec = tmp_path / "s.json"
    r = tool_scaffold_spec(regs, module="dut", out_spec=str(spec))
    assert r["ok"] is True
    from fpga_toolbox.golden_model import tool_gen_golden_model
    g = tool_gen_golden_model(str(spec), out_py=str(tmp_path / "g.py"))
    assert g["ok"] is True, g.get("error")  # the emitted spec feeds the golden model


def test_registered():
    assert "scaffold_spec" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 22