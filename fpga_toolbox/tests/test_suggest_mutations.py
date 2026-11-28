"""Tests for the v0.9.0 suggest_mutations tool.

Covers the roadmap item "coverage-driven mutation suggestion / auto-generate
mutation specs from RTL" -- ending the manual mutations.yaml cost:

  * candidate generation from real RTL (comparisons, arithmetic, reset, FSM, branch)
  * the emitted spec is directly loadable by mutation_runner.load_mutations
  * overlapping-operator handling: no invalid `<==` / `>==` mutants
  * comment/string immunity
  * registry wiring + call_tool dispatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.mutation_runner import load_mutations  # noqa: E402
from fpga_toolbox.registry import TOOL_REGISTRY, call_tool  # noqa: E402
from fpga_toolbox.suggest_mutations import tool_suggest_mutations  # noqa: E402

RTL = """
// leading comment: == != < > should be ignored inside comments
module fsm_dut #(parameter int DW = 8)(
  input  logic clk, input  logic rst_n, input  logic start,
  input  logic [DW-1:0] din, output logic [DW-1:0] dout, output logic done
);
  typedef enum logic [1:0] { IDLE, LOAD, RUN, DONE } state_t;
  state_t state, next;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) state <= IDLE;
    else        state <= next;
  end
  always_comb begin
    next = state; done = 1'b0;
    case (state)
      IDLE: if (start) next = LOAD;
      RUN:  if (din == 8'd255) next = DONE;
      default: next = IDLE;
    endcase
  end
  assign dout = (din < 8'd100) ? din : 8'd0;
  assign done = |din;
endmodule
"""


@pytest.fixture
def rtl_file(tmp_path: Path) -> Path:
    p = tmp_path / "fsm_dut.sv"
    p.write_text(RTL, encoding="utf-8")
    return p


def test_generates_candidates_across_categories(rtl_file: Path):
    r = tool_suggest_mutations(str(rtl_file))
    assert r["ok"], r.get("error")
    d = r["data"]
    assert d["total_suggested"] > 0
    cats = set(d["by_category"])
    assert {"comparison", "reset", "branch"} <= cats
    assert "fsm" in cats  # enum states IDLE/LOAD/RUN/DONE detected


def test_no_invalid_double_operator_mutants(rtl_file: Path):
    """The overlapping-operator mask must prevent invalid `x <== y;` / `x >== y;`."""
    r = tool_suggest_mutations(str(rtl_file), max_total=1000)
    for m in r["data"]["mutations"]:
        assert "<==" not in m["new"] and ">==" not in m["new"], m


def test_comments_and_strings_are_ignored(rtl_file: Path):
    r = tool_suggest_mutations(str(rtl_file))
    for m in r["data"]["mutations"]:
        # no candidate's window may live inside the leading comment line
        assert "leading comment" not in m["old"]


def test_out_spec_loadable_by_mutation_runner(rtl_file: Path, tmp_path: Path):
    out = tmp_path / "muts.yaml"
    r = tool_suggest_mutations(str(rtl_file), out_spec=str(out))
    assert r["ok"] and out.is_file()
    spec = load_mutations(out)  # must parse under the runner's schema
    assert len(spec) == r["data"]["total_suggested"]
    for m in spec:
        assert set(m) >= {"id", "file", "old", "new", "desc"}
        assert m["file"] == "fsm_dut.sv"
        assert m["id"].startswith("M")


def test_category_filter(rtl_file: Path):
    r = tool_suggest_mutations(str(rtl_file), categories=["comparison"])
    cats = {m["category"] for m in r["data"]["mutations"]}
    assert cats == {"comparison"}


def test_registered_and_dispatch(rtl_file: Path):
    assert "suggest_mutations" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 14
    r = call_tool("suggest_mutations", {"rtl_file": str(rtl_file)})
    assert r["ok"] and r["tool"] == "suggest_mutations"


def test_missing_file_is_error():
    r = call_tool("suggest_mutations", {"rtl_file": "/no/such.sv"})
    assert r["ok"] is False
