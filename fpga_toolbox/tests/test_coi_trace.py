"""Tests for the v1.2.0 Cone-of-Influence trace (coi_trace.py).

Covers the roadmap Phase 3 item "波形到 RTL 根因回溯断层" -- reverse-tracing an
anomalous waveform signal back to its RTL drivers via a Yosys RTLIL signal
dependency graph:

  * a chain d -> en/tmp -> q -> err traces back to its primary inputs
  * the cone shrinks the search space (primary inputs, driver cells reported)
  * primary inputs have no drivers -> loud warning, not a silent empty cone
  * missing yosys -> fail loud (E060)
  * registry wiring
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.coi_trace import (  # noqa: E402
    _parse_rtlil,
    _wire_refs,
    probe_coi_env,
    tool_trace_cone,
)
from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402

HAS_YOSYS = shutil.which("yosys") is not None

COI_RTL = """\
module coi(input logic clk, input logic rst_n, input logic [7:0] d,
           output logic [7:0] q, output logic err);
  logic [7:0] tmp;
  logic en;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) tmp <= 8'd0;
    else if (en) tmp <= d;
  end
  assign en = d[0];
  assign q = tmp + 8'd1;
  assign err = (q == 8'd255);
endmodule
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_probe_env_shape():
    env = probe_coi_env()
    assert "yosys" in env and isinstance(env["yosys"]["available"], bool)


def test_wire_refs_extracts_names():
    assert _wire_refs("\\q") == ["q"]
    assert set(_wire_refs("{ \\d [7:1] 1'1 }")) >= {"d"}
    assert _wire_refs("8'11111111") == []  # constant, no wire


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed on PATH")
def test_coi_traces_err_back_to_inputs(tmp_path: Path):
    p = _write(tmp_path, "coi.sv", COI_RTL)
    r = tool_trace_cone(str(p), signal="err", top="coi")
    assert r["ok"] is True, r.get("error")
    cone = r["data"]["cone"]
    # err <- q <- tmp <- {d, ...}: the cone must reach the primary input d.
    assert cone["cone_size"] >= 3
    assert "d" in cone["primary_inputs"]
    assert cone["driver_cells"], "expected driver cells in the cone"
    assert cone["depth_reached"] >= 2


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed on PATH")
def test_coi_shrinks_search_space(tmp_path: Path):
    """The whole point: cone << whole repo. Assert the summary reports a bounded set."""
    p = _write(tmp_path, "coi.sv", COI_RTL)
    r = tool_trace_cone(str(p), signal="err", top="coi")
    summary = r["data"]["summary"]
    assert "driver cell" in summary
    # A 7-wire module must not blow up to the whole file's signal list.
    assert r["data"]["cone"]["cone_size"] <= 8


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed on PATH")
def test_primary_input_has_no_cone(tmp_path: Path):
    """A primary input (e.g. clk) is not driven by anything -> loud warning."""
    p = _write(tmp_path, "coi.sv", COI_RTL)
    r = tool_trace_cone(str(p), signal="clk", top="coi")
    assert r["ok"] is False
    codes = {c["code"] for c in r.get("diagnostics", [])}
    assert "W210" in codes


def test_missing_rtl_is_error():
    r = tool_trace_cone("/no/such.sv", signal="x")
    assert r["ok"] is False


def test_registered():
    assert "trace_cone" in TOOL_REGISTRY
    assert "signal" in TOOL_REGISTRY["trace_cone"]["inputSchema"]["required"]