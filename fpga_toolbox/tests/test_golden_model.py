"""Tests for the v1.7.0 golden reference model / Oracle (golden_model.py).

Covers the Phase 4 roadmap item "从规格自动合成黄金参考模型（Golden Reference
Model / Scoreboard）" and the #1 structural problem, the "Oracle 难题":

  * the model is DUAL-BLIND: synthesized from the spec only, never reading RTL
  * reset  -> every register returns its declared reset value
  * write RW/WO honors the write-mask; RO/RSVD bits are sticky
  * write RO/RSVD -> ignored (no state change)
  * write W1C -> 1-bits clear; W1S -> 1-bits set
  * illegal/reserved address -> ERROR
  * the emitted standalone scoreboard is valid, importable Python with the
    same semantics
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.golden_model import (  # noqa: E402
    GoldenModel,
    _parse_spec,
    tool_gen_golden_model,
)
from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402

SPEC = """\
{
  "module": "dut",
  "bus": {"protocol": "APB", "addr_width": 8, "data_width": 32},
  "registers": [
    {"name": "RO",   "offset": "0x00", "attr": "RO",   "reset": "0x000000AA"},
    {"name": "RW",   "offset": "0x04", "attr": "RW",   "reset": "0x00000000",
     "fields": [{"name": "lo", "msb": 15, "lsb": 0, "access": "RW"}]},
    {"name": "W1C",  "offset": "0x08", "attr": "W1C",  "reset": "0x000000F3"},
    {"name": "W1S",  "offset": "0x0C", "attr": "W1S",  "reset": "0x00000000"},
    {"name": "RESV", "offset": "0x10", "attr": "RSVD", "reset": "0x00000000"}
  ]
}
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _model(tmp_path: Path) -> GoldenModel:
    spec = _write(tmp_path, "s.json", SPEC)
    info = _parse_spec(__import__("json").loads(spec.read_text(encoding="utf-8")))
    return GoldenModel(info)


def test_reset_returns_declared_values(tmp_path: Path):
    m = _model(tmp_path)
    assert m.state["RO"] == 0xAA
    assert m.state["W1C"] == 0xF3
    assert m.state["RW"] == 0


def test_rw_write_honors_mask_ro_bits_sticky(tmp_path: Path):
    m = _model(tmp_path)
    # RW has a 16-bit write-mask (low half); high half is read-only/sticky
    m.write(0x04, 0xFFFF1234)
    assert m.state["RW"] == 0x00001234  # high bits did not change


def test_ro_write_ignored(tmp_path: Path):
    m = _model(tmp_path)
    before = m.state["RO"]
    res = m.write(0x00, 0xFFFFFFFF)
    assert res["applied"] is False
    assert m.state["RO"] == before  # RO write ignored


def test_w1c_clears(tmp_path: Path):
    m = _model(tmp_path)
    m.write(0x08, 0xFFFFFFFF)
    assert m.state["W1C"] == 0  # all 1-bits cleared


def test_w1s_sets(tmp_path: Path):
    m = _model(tmp_path)
    m.write(0x0C, 0x0000000F)
    assert m.state["W1S"] == 0x0F  # 1-bits set


def test_illegal_address_errors(tmp_path: Path):
    m = _model(tmp_path)
    res = m.write(0xFC, 0xFFFFFFFF)
    assert res["resp"] == "ERROR"


def test_generates_valid_scoreboard_py(tmp_path: Path):
    spec = _write(tmp_path, "s.json", SPEC)
    out = tmp_path / "golden.py"
    r = tool_gen_golden_model(str(spec), out_py=str(out))
    assert r["ok"] is True and out.is_file()
    assert r["data"]["dual_blind"] is True
    spec2 = importlib.util.spec_from_file_location("golden", str(out))
    mod = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(mod)  # must be valid Python
    g = mod.GoldenModel()
    g.write(0x08, 0xFFFFFFFF)  # W1C clears
    assert g.read(0x08)["value"] == 0


def test_registered():
    assert "gen_golden_model" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 21


def test_missing_spec_is_error():
    r = tool_gen_golden_model("/no/such/spec.json")
    assert r["ok"] is False

# ------------------------------------- formal counterexample -> VCD (v1.9.0)


def test_formal_cex_dumps_vcd(tmp_path: Path):
    """A FAILED formal proof with out_vcd must emit a VCD that diagnose_waveform can read."""
    import shutil
    if not shutil.which("yosys"):
        pytest.skip("yosys not installed")
    from fpga_toolbox.formal_backend import tool_formal_verify
    from fpga_toolbox.waveform_diag import tool_diagnose_waveform

    rtl = tmp_path / "cex.sv"
    rtl.write_text(
        "module cex(input logic clk, input logic rst_n, input logic en, "
        "input logic [3:0] d, output logic [3:0] y);\n"
        "  always_ff @(posedge clk or negedge rst_n) if (!rst_n) y <= 0; else if (en) y <= d;\n"
        "  always @(posedge clk) assert (y == 4'd15);\n"
        "endmodule\n", encoding="utf-8")
    vcd = tmp_path / "cex.vcd"
    r = tool_formal_verify(str(rtl), mode="bmc", maxsteps=6, out_vcd=str(vcd))
    assert r["data"]["verdict"] == "FAILED"
    assert vcd.is_file() and vcd.stat().st_size > 0
    # the counterexample VCD is a real waveform the diagnostic tool accepts
    d = tool_diagnose_waveform(str(vcd))
    assert d["ok"] is True and d["data"]["signal_count"] >= 1
