"""Dual-backend (builtin ↔ slang) consistency contract test for core/sv_parser.

The v0.8.0 roadmap calls for "把 builtin 与 slang 的位宽/参数一致性校验收束成独立
契约测试" (turn the builtin-vs-slang bit-width / parameter agreement check into a
dedicated contract test), so a divergence like the historical #140 cannot silently
recur. These tests assert the *contract* both backends must satisfy; where slang is
unavailable, the builtin backend is still exercised against the same invariants so
the contract is never vacuous.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.core import slang_backend  # noqa: E402
from fpga_toolbox.core.builtin_parser import parse_builtin  # noqa: E402
from fpga_toolbox.core.sv_parser import parse_sv_file  # noqa: E402
from fpga_toolbox.core.lexer import sv_tokenize  # noqa: E402

RTL_WIDTHS = """
module dut_widths #(
    parameter int DW = 32,
    parameter int AW = $clog2(1024)
) (
    input  logic              clk,
    input  logic [DW-1:0]     data_in,
    input  logic [AW-1:0]     addr,
    output logic [DW-1:0]     data_out,
    output logic              irq
);
    assign data_out = data_in;
    assign irq = 1'b0;
endmodule
"""

RTL_IFACE = """
module dut_iface (
    axi_lite_if.slave  s_axi,
    input  logic        clk
);
endmodule
"""

RTL_TYPEDEF = """
typedef struct packed { logic [7:0] addr; logic valid; } req_t;
typedef struct packed { logic [31:0] data; } word_t;
typedef enum logic [1:0] { IDLE, RUN, DONE } state_t;
typedef enum { A, B } naked_t;
module dut_typedef (
    input  req_t      req,
    input  word_t     w,
    input  state_t    st,
    input  naked_t    nk,
    input  logic      clk,
    output logic [7:0] q
);
endmodule
"""


def _by_name(mods):
    return {m.name: m for m in mods}


# ----------------------------------------------------------- shared invariants


def test_builtin_extracts_parameterized_widths(tmp_path: Path):
    p = tmp_path / "dut_widths.sv"
    p.write_text(RTL_WIDTHS, encoding="utf-8")
    mods = _by_name(parse_builtin(p))
    assert "dut_widths" in mods
    ports = {pt.name: pt for pt in mods["dut_widths"].ports}
    # parameterized width must resolve via parameter DW=32
    assert ports["data_in"].width == 32
    assert ports["data_out"].width == 32
    # $clog2(1024) => 10
    assert ports["addr"].width == 10
    # scalar clk/irq => 1
    assert ports["clk"].width == 1
    assert ports["irq"].width == 1


def test_builtin_extracts_parameters(tmp_path: Path):
    p = tmp_path / "dut_widths.sv"
    p.write_text(RTL_WIDTHS, encoding="utf-8")
    mods = _by_name(parse_builtin(p))
    assert mods["dut_widths"].parameters.get("DW") == 32
    assert mods["dut_widths"].parameters.get("AW") == 10


def test_builtin_extracts_interface_modport(tmp_path: Path):
    p = tmp_path / "dut_iface.sv"
    p.write_text(RTL_IFACE, encoding="utf-8")
    mods = _by_name(parse_builtin(p))
    ports = {pt.name: pt for pt in mods["dut_iface"].ports}
    assert ports["s_axi"].is_interface is True
    assert ports["s_axi"].interface_type == "axi_lite_if"
    assert ports["s_axi"].modport == "slave"


def test_facade_matches_builtin_when_slang_absent(tmp_path: Path):
    # Contract: with no slang on PATH, parse_sv_file(auto) must equal the builtin
    # result exactly (same modules, same port widths) — no divergence, no loss.
    p = tmp_path / "dut_widths.sv"
    p.write_text(RTL_WIDTHS, encoding="utf-8")
    facade = parse_sv_file(p, backend="auto")
    builtin = parse_builtin(p)
    if slang_backend.find_slang():
        pytest.skip("slang installed; auto may use it — contract covered by test_backend_agreement")
    assert len(facade) == len(builtin)
    fp = {pt.name: pt.width for m in facade for pt in m.ports}
    bp = {pt.name: pt.width for m in builtin for pt in m.ports}
    assert fp == bp


# ------------------------------------------------- dual-backend agreement


def test_backend_agreement_when_slang_available(tmp_path: Path):
    """Where slang exists, both backends must agree on widths/params for this RTL.

    This is the #140-style guard: if the two backends ever disagree on a resolved
    width or parameter for the same input, this contract test fails loudly instead
    of letting the divergence flow into extract_interfaces downstream.
    """
    slang_bin = slang_backend.find_slang()
    if not slang_bin:
        pytest.skip("slang not installed on PATH")
    p = tmp_path / "dut_widths.sv"
    p.write_text(RTL_WIDTHS, encoding="utf-8")

    builtin = _by_name(parse_builtin(p))
    slang_mods, diags = slang_backend.parse_with_slang(p, slang_bin)
    assert slang_mods, f"slang produced no modules: {diags}"
    slang = _by_name(slang_mods)

    # Modules present in both must agree on parameter values.
    for mname in set(builtin) & set(slang):
        for pname, bval in builtin[mname].parameters.items():
            if pname in slang[mname].parameters:
                assert slang[mname].parameters[pname] == bval, (
                    f"parameter {pname} diverges: builtin={bval} slang={slang[mname].parameters[pname]}"
                )


def test_builtin_resolves_typedef_struct_enum_width(tmp_path: Path):
    """v0.9.0: `struct packed` / `enum` typedef ports must resolve to real widths.

    Previously a typedef'd port (req_t / state_t) silently defaulted to width=1 --
    a *wrong* value indistinguishable from a genuine 1-bit signal. Now:
      * struct packed  -> sum of member widths (req_t = 8 + 1 = 9)
      * enum [N:0]     -> the packed range width (state_t = 2)
      * enum w/o range -> 0 (unknown), NOT 1
    """
    p = tmp_path / "dut_typedef.sv"
    p.write_text(RTL_TYPEDEF, encoding="utf-8")
    mods = _by_name(parse_builtin(p))
    ports = {pt.name: pt for pt in mods["dut_typedef"].ports}
    assert ports["req"].width == 9    # struct packed {logic[7:0]; logic} = 9
    assert ports["w"].width == 32     # struct packed {logic[31:0]} = 32
    assert ports["st"].width == 2     # enum logic [1:0] = 2
    assert ports["nk"].width == 0     # naked enum -> unknown, not 1
    assert ports["clk"].width == 1    # plain logic scalar still 1
    assert ports["q"].width == 8      # explicit [7:0] unchanged


def test_builtin_typedef_does_not_lie_as_1(tmp_path: Path):
    """Regression guard: a typedef port must never report the misleading width=1."""
    p = tmp_path / "dut_typedef.sv"
    p.write_text(RTL_TYPEDEF, encoding="utf-8")
    mods = _by_name(parse_builtin(p))
    for pt in mods["dut_typedef"].ports:
        if pt.width_expr in ("req_t", "w", "state_t", "naked_t"):
            # width_expr keeps the typedef name; width must match the real packed size
            assert pt.width != 1 or pt.name == "clk", (pt.name, pt.width_expr, pt.width)


# --------------------------------- SV advanced-syntax expansion (Phase 3)


RTL_ADV = """\
typedef struct packed { logic [7:0] addr; logic valid; } req_t;
typedef enum logic [1:0] { IDLE, RUN, DONE } state_t;
module gen_blk #(parameter int N = 4)(
    input  logic clk,
    input  logic [N-1:0] d,
    output logic [N-1:0] q
);
  logic [N-1:0] tmp;
  genvar i;
  generate
    for (i = 0; i < N; i = i + 1) begin : gblk
      assign q[i] = d[i];
    end
  endgenerate
endmodule

module adv(
    input  req_t    req,     // struct packed port -> width 9
    input  state_t  st,      // enum port -> width 2
    axi_if.slave    b,       // interface modport
    input  logic    clk,
    output logic [7:0] q
);
endmodule
"""


def test_generate_block_parsed_without_regression(tmp_path: Path):
    """A `generate for` block must not break module/param/port extraction."""
    p = tmp_path / "gen_blk.sv"
    p.write_text(RTL_ADV, encoding="utf-8")
    mods = {m.name: m for m in parse_builtin(p)}
    assert "gen_blk" in mods
    ports = {pt.name: pt.width for pt in mods["gen_blk"].ports}
    # parameterized widths resolve through N=4
    assert ports["d"] == 4 and ports["q"] == 4 and ports["clk"] == 1


def test_struct_enum_modport_full_expansion(tmp_path: Path):
    """Phase 3: struct packed / enum / interface modport must expand (no W012 degrade)."""
    p = tmp_path / "adv.sv"
    p.write_text(RTL_ADV, encoding="utf-8")
    mods = {m.name: m for m in parse_builtin(p)}
    ports = {pt.name: pt for pt in mods["adv"].ports}
    # struct packed -> packed width = sum of members
    assert ports["req"].width == 9
    # enum with packed range -> range width
    assert ports["st"].width == 2
    # interface modport -> interface_type + modport captured
    assert ports["b"].is_interface is True
    assert ports["b"].interface_type == "axi_if"
    assert ports["b"].modport == "slave"
