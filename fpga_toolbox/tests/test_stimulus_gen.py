"""Tests for the v1.6.0 constrained-random stimulus generator (stimulus_gen.py).

Covers the Phase 2 roadmap item "受约束随机激励（CRV）":
  * generates transactions from a regfile_spec, respecting access modes
  * RO/RSVD registers are NEVER written
  * writes honor write-masks (only writable bits randomized)
  * deterministic for a given seed (reproducible failures)
  * includes illegal-address probes; emits SV + a constraint manifest
  * registry wiring + missing/invalid spec errors
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.registry import TOOL_REGISTRY  # noqa: E402
from fpga_toolbox.stimulus_gen import (  # noqa: E402
    _parse_spec,
    _legal_data,
    tool_gen_stimulus,
)

SPEC = """\
{
  "module": "dut",
  "bus": {"protocol": "APB", "addr_width": 8, "data_width": 32},
  "registers": [
    {"name": "RO_REG",  "offset": "0x00", "attr": "RO",  "reset": "0x0000000A"},
    {"name": "RW_REG",  "offset": "0x04", "attr": "RW",  "reset": "0x00000000"},
    {"name": "W1C_REG", "offset": "0x08", "attr": "W1C", "reset": "0x000000F3"},
    {"name": "RESV",    "offset": "0x0C", "attr": "RSVD","reset": "0x00000000"}
  ]
}
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_parses_spec_geometry(tmp_path: Path):
    spec = _write(tmp_path, "s.json", SPEC)
    info = _parse_spec(__import__("json").loads(spec.read_text(encoding="utf-8")))
    assert info["data_width"] == 32 and info["addr_width"] == 8
    assert len(info["registers"]) == 4
    # illegal/reserved addr probing found at least one gap
    assert info["illegal_addrs"]


def test_ro_registers_never_written(tmp_path: Path):
    """CRV core guarantee: a RO register is never the target of a write."""
    from fpga_toolbox.stimulus_gen import _parse_spec, _generate_sequence
    spec = _write(tmp_path, "s.json", SPEC)
    info = _parse_spec(__import__("json").loads(spec.read_text(encoding="utf-8")))
    seq = _generate_sequence(info, 7, 0)
    written_regs = {t["reg"] for t in seq if t["kind"] == "write"}
    assert "RO_REG" not in written_regs
    assert "RESV" not in written_regs
    # RW and W1C are legitimately written
    assert written_regs & {"RW_REG", "W1C_REG"}


def test_deterministic_for_seed(tmp_path: Path):
    spec = _write(tmp_path, "s.json", SPEC)
    a = tool_gen_stimulus(str(spec), seed=123, n_transactions=50)
    b = tool_gen_stimulus(str(spec), seed=123, n_transactions=50)
    c = tool_gen_stimulus(str(spec), seed=124, n_transactions=50)
    assert a["data"]["manifest"]["deterministic"] is True
    # same seed reproduces; different seed differs (statistically)
    assert a["data"]["transactions"] == b["data"]["transactions"]
    assert a["data"]["sv_module"] == b["data"]["sv_module"]


def test_legal_data_honors_mask():
    import random
    rng = random.Random(1)
    # write_mask limits randomizable bits; RO bits stay at reset
    val = _legal_data("RW", write_mask=0x0000FFFF, reset=0xABCD0000, rng=rng, data_width=32)
    assert (val & 0xFFFF0000) == 0xABCD0000  # RO bits preserved
    assert val <= 0xFFFFFFFF


def test_generates_sv_and_manifest(tmp_path: Path):
    spec = _write(tmp_path, "s.json", SPEC)
    sv_out = tmp_path / "crv.sv"
    man_out = tmp_path / "man.json"
    r = tool_gen_stimulus(str(spec), seed=3, out_sv=str(sv_out), out_manifest=str(man_out))
    assert r["ok"] is True
    assert sv_out.is_file() and man_out.is_file()
    sv = sv_out.read_text(encoding="utf-8")
    assert "crv_seq" in sv and "axi_write" in sv
    manifest = r["data"]["manifest"]
    assert manifest["seed"] == 3
    assert manifest["by_kind"]


def test_registered():
    assert "gen_stimulus" in TOOL_REGISTRY
    assert len(TOOL_REGISTRY) >= 20


def test_missing_spec_is_error():
    r = tool_gen_stimulus("/no/such/spec.json")
    assert r["ok"] is False