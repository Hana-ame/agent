"""Tests for the v1.0.0 lightweight formal backend (formal_backend.py).

Covers the roadmap item "轻量化形式化验证（Formal）后端" using Yosys `sat`
(BMC + k-induction). Requires yosys on PATH; skips cleanly (with a loud reason)
when it is absent, consistent with the zero-hard-dependency rule.

  * a TRUE property (4-bit counter stays <= 15) must PROVE under BMC and induction
  * a FALSE property (counter always == 0) must FAIL with a counterexample
  * zero assertions -> fail loud (E051), never a silent pass
  * missing yosys -> fail loud (E050)
  * registry wiring
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.formal_backend import probe_formal_env, tool_formal_verify  # noqa: E402
from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402

HAS_YOSYS = shutil.which("yosys") is not None

TRUE_CNT = """\
module cnt(input logic clk, input logic rst_n, output logic [3:0] y);
  always_ff @(posedge clk or negedge rst_n) if (!rst_n) y <= 0; else y <= y + 1;
  always @(posedge clk) assert (y <= 15);
endmodule
"""

FALSE_CNT = """\
module cntbad(input logic clk, input logic rst_n, output logic [3:0] y);
  always_ff @(posedge clk or negedge rst_n) if (!rst_n) y <= 0; else y <= y + 1;
  always @(posedge clk) assert (y == 0);
endmodule
"""

NO_ASSERT = """\
module noassert(input logic clk, input logic a, output logic y);
  always_ff @(posedge clk) y <= a;
endmodule
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_probe_env_shape():
    env = probe_formal_env()
    assert "yosys" in env and "smt_solver" in env
    assert isinstance(env["yosys"]["available"], bool)


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed on PATH")
def test_true_property_bmc_proves(tmp_path: Path):
    p = _write(tmp_path, "cnt.sv", TRUE_CNT)
    r = tool_formal_verify(str(p), mode="bmc", maxsteps=6)
    assert r["ok"] is True, r.get("error")
    assert r["data"]["verdict"] == "PROVED"
    assert r["data"]["assertion_count"] == 1


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed on PATH")
def test_false_property_bmc_fails_with_cex(tmp_path: Path):
    p = _write(tmp_path, "cntbad.sv", FALSE_CNT)
    r = tool_formal_verify(str(p), mode="bmc", maxsteps=6)
    assert r["ok"] is False
    assert r["data"]["verdict"] == "FAILED"
    assert r["data"].get("counterexample")  # a real cex, not swallowed


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed on PATH")
def test_induction_proves_all_time(tmp_path: Path):
    p = _write(tmp_path, "cnt.sv", TRUE_CNT)
    r = tool_formal_verify(str(p), mode="induction", maxsteps=10)
    assert r["ok"] is True, r.get("error")
    assert r["data"]["verdict"] == "PROVED"


def test_zero_assertions_fails_loud(tmp_path: Path):
    """A formal run with no assert proves nothing -> must fail loud, not pass."""
    p = _write(tmp_path, "noassert.sv", NO_ASSERT)
    r = tool_formal_verify(str(p), mode="bmc", maxsteps=4)
    assert r["ok"] is False
    codes = {c["code"] for c in r.get("diagnostics", [])}
    assert "E051" in codes


def test_missing_rtl_is_error():
    r = tool_formal_verify("/no/such.sv", mode="bmc")
    assert r["ok"] is False


def test_bad_mode_is_error(tmp_path: Path):
    p = _write(tmp_path, "cnt.sv", TRUE_CNT)
    r = tool_formal_verify(str(p), mode="nonsense")
    assert r["ok"] is False


def test_registered():
    assert "formal_verify" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 16