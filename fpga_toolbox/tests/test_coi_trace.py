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

# ----------------------------------- native Wishbone detection (v1.10.0)


def test_extract_interfaces_detects_wishbone(tmp_path: Path):
    """Phase 3 remaining-protocol item: Wishbone (classic) is now a native protocol."""
    from fpga_toolbox.core.sv_parser import parse_sv_file
    from fpga_toolbox.iface_extractor import classify_module

    rtl = tmp_path / "wb.sv"
    rtl.write_text(
        "module wb_slave(input wire wb_clk, input wire wb_rst,\n"
        "  input wire wb_cyc_i, input wire wb_stb_i, input wire wb_we_i,\n"
        "  input wire [31:0] wb_dat_i, output wire [31:0] wb_dat_o,\n"
        "  input wire [31:0] wb_adr_i, output wire wb_ack_o,\n"
        "  input wire [3:0] wb_sel_i);\n"
        "  assign wb_dat_o = 32'h0;\n"
        "  assign wb_ack_o = wb_cyc_i & wb_stb_i;\n"
        "endmodule\n", encoding="utf-8")
    mods = parse_sv_file(rtl)
    r = classify_module(mods[0])
    ifaces = r.get("interfaces", [])
    wb = [i for i in ifaces if i["protocol"] == "wishbone"]
    assert wb, f"expected a wishbone interface, got {[i['protocol'] for i in ifaces]}"
    w = wb[0]
    assert w["role"] == "slave"
    assert w["addr_width"] == 32 and w["data_width"] == 32
    assert w["missing_signals"] == []  # all classic WB signals present
    assert w["port_map"]["dat_w"] == "wb_dat_o"   # slave data-out
    assert w["port_map"]["dat_r"] == "wb_dat_i"   # slave data-in


# ----------------------------------- native i2c/uart detection (v1.11.0)


def test_extract_interfaces_detects_i2c_and_uart(tmp_path: Path):
    """Phase 3 remaining-protocol item: I2C (scl+sda) and UART (txd+rxd) are native."""
    from fpga_toolbox.core.sv_parser import parse_sv_file
    from fpga_toolbox.iface_extractor import classify_module

    rtl = tmp_path / "io.sv"
    rtl.write_text(
        "module io_block(input wire clk, input wire rst_n,\n"
        "  input wire i2c_scl, inout wire i2c_sda,\n"
        "  output wire uart_txd, input wire uart_rxd);\n"
        "  assign uart_txd = i2c_sda & i2c_scl;\n"
        "endmodule\n", encoding="utf-8")
    mods = parse_sv_file(rtl)
    r = classify_module(mods[0])
    protos = {i["protocol"]: i for i in r.get("interfaces", [])}
    assert "i2c" in protos, list(protos)
    assert {"scl", "sda"} <= set(protos["i2c"]["port_map"])
    assert "uart" in protos
    assert {"txd", "rxd"} <= set(protos["uart"]["port_map"])
    # Two-wire protocols have no master/slave sense -> honest "unknown".
    assert protos["i2c"]["role"] == "unknown"
    assert protos["uart"]["role"] == "unknown"


# ----------------------------------- native SPI detection (v1.12.0)


def test_extract_interfaces_detects_spi(tmp_path: Path):
    """Phase 3: SPI (sclk + cs_n + mosi + miso) is a native protocol; role=unknown."""
    from fpga_toolbox.core.sv_parser import parse_sv_file
    from fpga_toolbox.iface_extractor import classify_module

    rtl = tmp_path / "spi.sv"
    rtl.write_text(
        "module spi_slave(input wire clk, input wire spi_sclk, input wire spi_cs_n,\n"
        "  input wire spi_mosi, output wire spi_miso);\n"
        "  assign spi_miso = spi_mosi;\n"
        "endmodule\n", encoding="utf-8")
    mods = parse_sv_file(rtl)
    r = classify_module(mods[0])
    protos = {i["protocol"]: i for i in r.get("interfaces", [])}
    assert "spi" in protos, list(protos)
    assert {"sclk", "cs_n", "mosi", "miso"} <= set(protos["spi"]["port_map"])
    assert protos["spi"]["missing_signals"] == []
    # mosi/miso sense is direction-dependent -> honest "unknown"
    assert protos["spi"]["role"] == "unknown"
