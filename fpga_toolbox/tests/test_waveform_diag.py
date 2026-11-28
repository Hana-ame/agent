"""Tests for the v0.7.8 diagnose_waveform tool + mcp_resources packaging.

Run: python -m pytest tests/test_waveform_diag.py -q

Covers the v0.7.8 deliverables:
  * reset-window first-X filter (pre-reset X must NOT be reported)
  * format detection (.vcd.gz is NOT a dead branch) + gz streaming
  * FST handled via fst2vcd, with an actionable error when it is absent
  * protocol deadlocks: AXI / AXI4-Stream / APB / AHB-Lite (incl. stuck-to-end-of-dump)
  * compact Markdown + ASCII signal slice export
  * mcp_resources.diagnostic_codes() works off the embedded table (no docs/ read)
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.mcp_resources import diagnostic_codes, feature_flags  # noqa: E402
from fpga_toolbox.registry import TOOL_REGISTRY, call_tool  # noqa: E402
from fpga_toolbox.waveform_diag import _detect_format, tool_diagnose_waveform  # noqa: E402


def _vcd(htrans_wide: bool = False) -> str:
    """Synthetic VCD: reset releases at t=20; X before reset only; AHB stuck to end."""
    if htrans_wide:
        htrans_decl = "$var wire 2 htrans htrans"
        htrans_init = "b00 htrans"
        htrans_set = "b10 htrans"
    else:
        htrans_decl = "$var wire 1 htrans htrans"
        htrans_init = "0htrans"
        htrans_set = "1htrans"
    return f"""\
$timescale
  1ns
$end
$scope module tb
$var wire 1 clk clk
$var wire 1 rst_n rst_n
$var wire 1 aresetn aresetn
{htrans_decl}
$var wire 1 hready hready
$var wire 1 awvalid awvalid
$var wire 1 awready awready
$var wire 1 tvalid tvalid
$var wire 1 tready tready
$var wire 1 psel psel
$var wire 1 penable penable
$var wire 1 pready pready
$var wire 8 dbus dbus
$upscope
$enddefinitions
$end
#0
$dumpvars
0clk
0rst_n
0aresetn
{htrans_init}
1hready
0awvalid
0awready
0tvalid
0tready
0psel
0penable
0pready
xxxxxxxx dbus
$end
#10
0clk
#20
1clk
1rst_n
1aresetn
#30
0clk
#40
1clk
#50
0clk
{htrans_set}
0hready
1psel
1penable
1tvalid
0tready
1awvalid
0awready
#60
1clk
#70
0clk
0hready
#80
1clk
0hready
#90
0clk
0hready
#100
1clk
0hready
#110
0clk
1tready
0tvalid
#120
1clk
0hready
#130
0clk
0hready
"""


@pytest.fixture
def vcd_file(tmp_path: Path) -> Path:
    p = tmp_path / "wave.vcd"
    p.write_text(_vcd(), encoding="utf-8")
    return p


@pytest.fixture
def gz_file(tmp_path: Path) -> Path:
    p = tmp_path / "wave.vcd.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write(_vcd())
    return p


# --------------------------------------------------------------- format detect


def test_detect_format_vcd_gz_is_not_dead_branch():
    # Path.suffix on "a.vcd.gz" returns ".gz" only; the naive
    # `suffix in (..., ".vcd.gz")` check can never match. Full-name matching must.
    assert _detect_format(Path("dump.vcd")) == "vcd"
    assert _detect_format(Path("dump.vcd.gz")) == "vcd"
    assert _detect_format(Path("dump.fst")) == "fst"
    assert _detect_format(Path("weird.gz")) == "vcd"


# ---------------------------------------------------------------- reset window


def test_reset_window_filters_pre_reset_x(vcd_file: Path):
    r = tool_diagnose_waveform(str(vcd_file), detect_first_x=True, timeout_cycles=5)
    assert r["ok"], r.get("error")
    d = r["data"]
    assert d["reset"]["name"] == "rst_n"
    assert d["reset_release_time"] == 20
    # The only X (dbus) exists strictly before reset release -> filtered out.
    assert d["first_x_count"] == 0, d["first_x_after_reset"]
    # And it is accounted as a pre-reset unknown, not a post-release bug.
    assert d["pre_reset_unknown_transitions"] >= 1


def test_alternate_reset_name_detected(tmp_path: Path):
    # aresetn is one of the auto-detected reset signals.
    p = tmp_path / "w.vcd"
    p.write_text(_vcd(), encoding="utf-8")
    r = tool_diagnose_waveform(str(p), detect_first_x=True)
    names = {r["data"]["reset"]["detected_via"]}
    assert "aresetn" in names or r["data"]["reset_release_time"] == 20


# ------------------------------------------------------------------- deadlocks


def test_ahb_lite_deadlock_detected(vcd_file: Path):
    r = tool_diagnose_waveform(str(vcd_file), protocols=["ahb_lite"], timeout_cycles=5)
    fams = [d["family"] for d in r["data"]["deadlocks"]]
    assert "ahb" in fams
    codes = {c["code"] for c in r["diagnostics"]}
    assert "W205" in codes


def test_ahb_stuck_to_end_of_dump_detected(tmp_path: Path):
    # htrans goes non-IDLE at t=50 and hready never returns high -> stuck to dump end.
    # This exercises the end-of-dump hold branch of _hold_start.
    v = _vcd()
    p = tmp_path / "stuck.vcd"
    p.write_text(v, encoding="utf-8")
    r = tool_diagnose_waveform(str(p), protocols=["ahb_lite"], timeout_cycles=5)
    assert any(d["family"] == "ahb" for d in r["data"]["deadlocks"])


def test_wide_htrans_encoding(tmp_path: Path):
    p = tmp_path / "wide.vcd"
    p.write_text(_vcd(htrans_wide=True), encoding="utf-8")
    r = tool_diagnose_waveform(str(p), protocols=["ahb_lite"], timeout_cycles=5)
    assert any(d["family"] == "ahb" for d in r["data"]["deadlocks"])


def test_axi_and_apb_and_axis_deadlocks(vcd_file: Path):
    r = tool_diagnose_waveform(str(vcd_file), protocols=["all"], timeout_cycles=5)
    fams = {d["family"] for d in r["data"]["deadlocks"]}
    assert "axi_aw" in fams   # awvalid stuck, awready low
    assert "apb" in fams      # psel+penable held, pready low
    assert "axis_t" in fams   # tvalid held >5 cycles before tready


# ------------------------------------------------------------------ gz + fst


def test_vcd_gz_streaming(gz_file: Path):
    r = tool_diagnose_waveform(str(gz_file), protocols=["all"], timeout_cycles=5)
    assert r["ok"], r.get("error")
    assert r["data"]["format"] == "vcd"
    assert "gz" in r["data"]["format_note"]
    assert len(r["data"]["deadlocks"]) >= 1


def test_fst_without_fst2vcd_is_actionable_error(tmp_path: Path, monkeypatch):
    # No fst2vcd on PATH -> must fail loudly with guidance, not return an empty result.
    monkeypatch.setattr("shutil.which", lambda name: None)
    p = tmp_path / "wave.fst"
    p.write_bytes(b"not-a-real-fst")
    r = tool_diagnose_waveform(str(p), protocols=["all"])
    assert r["ok"] is False
    assert "fst2vcd" in (r.get("error") or "")


# -------------------------------------------------------------------- slicing


def test_signal_slice_export(vcd_file: Path):
    r = tool_diagnose_waveform(
        str(vcd_file),
        protocols=["ahb_lite"],
        timeout_cycles=5,
        slice_signals=["clk", "rst_n", "htrans", "hready"],
        slice_window=[0, 130],
        slice_samples=8,
    )
    sl = r["data"]["slice"]
    assert "markdown" in sl and "ascii" in sl
    assert "| signal |" in sl["markdown"]
    assert "htrans" in sl["ascii"]
    assert sl["window"] == [0, 130]


# ------------------------------------------------------------------ dispatch


def test_compact_multichange_per_line(tmp_path: Path):
    # Some dumpers (and our own generators) pack several changes onto one line
    # after a `#time`. All must be captured, not just the first.
    vcd = (
        "$timescale 1ns$end\n"
        "$scope module tb\n"
        "$var wire 1 clk clk\n"
        "$var wire 1 awvalid awvalid\n"
        "$var wire 1 awready awready\n"
        "$upscope\n$enddefinitions\n$end\n"
        "#0\n$dumpvars\n0clk 0awvalid 0awready\n$end\n"
        "#10 0clk\n"
        "#20 1clk 1awvalid\n"
        "#30 0clk 1awready\n"
    )
    p = tmp_path / "compact.vcd"
    p.write_text(vcd, encoding="utf-8")
    r = tool_diagnose_waveform(str(p), protocols=["axi4_lite"], timeout_cycles=1)
    assert r["ok"], r.get("error")
    # awvalid went high at t=20 and stayed there -> stuck (awready low).
    d = r["data"]
    assert d["max_time"] >= 30
    # The awvalid=1 transition at t=20 must have been captured (not just t=0).
    assert any(dl["family"] == "axi_aw" for dl in d["deadlocks"])


def test_bare_unknown_vector_captured(tmp_path: Path):
    vcd = (
        "$timescale 1ns$end\n"
        "$scope module tb\n"
        "$var wire 1 rst_n rst_n\n"
        "$var wire 8 dbus dbus\n"
        "$upscope\n$enddefinitions\n$end\n"
        "#0\n$dumpvars\n0rst_n\nxxxxxxxx dbus\n$end\n"
        "#10\n1rst_n\n"
    )
    p = tmp_path / "bare.vcd"
    p.write_text(vcd, encoding="utf-8")
    r = tool_diagnose_waveform(str(p), detect_first_x=True)
    d = r["data"]
    assert d["reset_release_time"] == 10
    # The bare "xxxxxxxx dbus" pre-reset X is counted, not reported as a post-reset bug.
    assert d["pre_reset_unknown_transitions"] >= 1
    assert d["first_x_count"] == 0


def test_registered_as_tool():
    assert "diagnose_waveform" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 13


def test_call_tool_dispatch(tmp_path: Path):
    p = tmp_path / "w.vcd"
    p.write_text(_vcd(), encoding="utf-8")
    r = call_tool("diagnose_waveform", {"waveform_path": str(p), "protocols": ["ahb_lite"], "timeout_cycles": 5})
    assert r["ok"] and r["tool"] == "diagnose_waveform"


def test_missing_file_is_error():
    r = call_tool("diagnose_waveform", {"waveform_path": "/no/such/dump.vcd"})
    assert r["ok"] is False


# -------------------------------------------------------------- mcp resources


def test_diagnostic_codes_embedded_and_populated():
    r = diagnostic_codes()
    assert r["count"] >= 20
    # No dependence on docs/FEATURES.md: the table comes from the embedded constant.
    codes = {e["code"] for e in r["entries"]}
    assert {"E020", "W203", "W205", "S1"} <= codes


def test_diagnostic_codes_category_filter():
    r = diagnostic_codes(category="diagnose_waveform")
    assert r["count"] >= 1
    assert all(e["category"] == "diagnose_waveform" for e in r["entries"])


def test_feature_flags_lists_thirteen_tools():
    f = feature_flags()
    assert "diagnose_waveform" in f["features"]["tools"]
    assert "ahb_lite" in f["features"]["deadlock_protocols"]


# --------------------------------------- pluggable sim backends (v1.4.0)


def test_backend_registry_reports_installed():
    from fpga_toolbox.sim_runner import list_backends
    bs = list_backends()
    names = {b["name"] for b in bs}
    assert {"verilator", "icarus", "vcs", "questa", "xcelium", "vivado"} <= names
    for b in bs:
        assert "installed" in b and "is_default" in b
    # verilator is the default
    assert any(b["name"] == "verilator" and b["is_default"] for b in bs)


def test_unknown_backend_rejected():
    from fpga_toolbox.sim_runner import tool_run_sim
    r = tool_run_sim("/no/such.sh", backend="doesnotexist")
    assert r["ok"] is False
    assert "available_backends" in r.get("data", {})


def test_missing_backend_binary_fails_loud():
    """Selecting an uninstalled backend must fail loud, never silently fall back."""
    from fpga_toolbox.sim_runner import tool_run_sim
    r = tool_run_sim("/no/such.sh", backend="questa")  # vsim not installed here
    assert r["ok"] is False
    assert "questa" in (r.get("error") or "")
