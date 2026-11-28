"""Golden Reference Model / Oracle synthesized from a register spec (v1.7.0).

Closes the Phase 4 roadmap item "从规格自动合成黄金参考模型（Golden Reference
Model / Python Scoreboard）" and directly attacks the roadmap's #1 structural
problem: the **Oracle 难题 (specification ambiguity)**.

The core insight: if an agent reads the RTL to decide what the expected behavior
is, it will treat RTL bugs as correct behavior and test them green. The fix is
**dual-blind separation** -- the golden model is synthesized *purely* from the
register spec (the same ``regfile_spec`` JSON ``validate_contract`` consumes) and
**never reads the RTL**. It is the independent authority for "what the design
should do", used as a scoreboard to check the RTL against.

Modeled semantics (derived from the spec, not the RTL):
  * reset        -> every register returns its declared ``reset`` value;
  * write (RW/WO)-> only bits in the register's write-mask change; RO/RSVD bits
                    are sticky and ignored on write;
  * write (W1C)  -> writing 1 clears those bits; writing 0 leaves them;
  * write (W1S)  -> writing 1 sets those bits; writing 0 leaves them;
  * write (RO/RSVD) -> ignored entirely (no state change);
  * read         -> returns the current modeled value;
  * illegal addr -> an error response (spec-declared reserved space).

The model is intentionally small and side-effect-free so a reviewer can audit the
*spec-derived* expectation in a few lines, independent of the RTL under test.
Pure Python; no simulator or RTL access required.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result
from .stimulus_gen import _parse_spec, _to_int


class GoldenModel:
    """A spec-derived reference model. Never reads RTL."""

    def __init__(self, spec_info: Dict[str, Any]):
        self.data_width = spec_info["data_width"]
        self.addr_width = spec_info["addr_width"]
        self.registers = {r["name"]: dict(r) for r in spec_info["registers"]}
        self.by_offset = {r["offset"]: r for r in spec_info["registers"]}
        self.state: Dict[str, int] = {n: r["reset"] & self._full() for n, r in self.registers.items()}
        self.illegal_addrs = set(spec_info["illegal_addrs"])
        self.transaction_log: List[Dict[str, Any]] = []

    def _full(self) -> int:
        return (1 << self.data_width) - 1

    def _reg_at(self, offset: int) -> Optional[Dict[str, Any]]:
        return self.by_offset.get(offset)

    # ------------------------------------------------------------- access ops

    def reset(self) -> None:
        self.state = {n: r["reset"] & self._full() for n, r in self.registers.items()}
        self.transaction_log.append({"op": "reset"})

    def write(self, offset: int, data: int) -> Dict[str, Any]:
        reg = self._reg_at(offset)
        data &= self._full()
        if reg is None:
            illegal = offset in self.illegal_addrs
            self.transaction_log.append({"op": "write", "offset": offset, "resp": "ERROR",
                                         "reason": "illegal/reserved address" if illegal else "unmapped"})
            return {"resp": "ERROR", "legal": False, "reason": "unmapped address"}
        attr = reg["attr"]
        name = reg["name"]
        mask = reg["write_mask"]
        before = self.state[name]
        if attr in ("RO", "RSVD"):
            # ignored entirely -- no state change
            self.transaction_log.append({"op": "write", "reg": name, "offset": offset,
                                         "resp": "OKAY", "applied": False,
                                         "reason": f"{attr} write ignored"})
            return {"resp": "OKAY", "legal": True, "applied": False, "value": self.state[name]}
        if attr == "W1C":
            # write-1-to-clear: 1 bits clear, 0 bits leave
            self.state[name] = before & ~data & self._full()
        elif attr == "W1S":
            self.state[name] = before | data & mask
        else:  # RW / WO -- honor write-mask, RO bits sticky
            self.state[name] = (data & mask) | (before & ~mask & self._full())
        self.transaction_log.append({"op": "write", "reg": name, "offset": offset,
                                     "before": before, "after": self.state[name],
                                     "resp": "OKAY", "applied": True})
        return {"resp": "OKAY", "legal": True, "applied": True, "value": self.state[name]}

    def read(self, offset: int) -> Dict[str, Any]:
        reg = self._reg_at(offset)
        if reg is None:
            self.transaction_log.append({"op": "read", "offset": offset, "resp": "ERROR"})
            return {"resp": "ERROR", "legal": False, "value": None}
        self.transaction_log.append({"op": "read", "reg": reg["name"], "offset": offset,
                                     "value": self.state[reg["name"]], "resp": "OKAY"})
        return {"resp": "OKAY", "legal": True, "value": self.state[reg["name"]]}

    def expected_read(self, name: str) -> int:
        return self.state[name]

    def reset_values(self) -> Dict[str, int]:
        return {n: r["reset"] & self._full() for n, r in self.registers.items()}


def tool_gen_golden_model(
    spec: str,
    out_py: Optional[str] = None,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Synthesize a spec-derived golden reference model / scoreboard from a register spec.

    Dual-blind: reads ONLY the spec, never the RTL under test.
    """
    sp = Path(spec)
    if not sp.is_file():
        return err_result("gen_golden_model", f"Spec file not found: {spec}")
    try:
        parsed = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        return err_result("gen_golden_model", f"Invalid spec JSON: {exc}")

    info = _parse_spec(parsed)
    if not info["registers"]:
        return err_result("gen_golden_model", "Spec contains no registers; nothing to model.")

    model = GoldenModel(info)
    reset_values = model.reset_values()

    # Exercise the semantics to produce an auditable behavior table.
    behavior: List[Dict[str, Any]] = []
    for name, reg in model.registers.items():
        behavior.append({"register": name, "offset": reg["offset"], "attr": reg["attr"],
                         "reset": reset_values[name], "write_mask": reg["write_mask"]})

    data: Dict[str, Any] = {
        "spec": str(sp.resolve()),
        "module": info["module"],
        "data_width": info["data_width"],
        "addr_width": info["addr_width"],
        "register_count": len(model.registers),
        "reset_values": reset_values,
        "behavior_table": behavior,
        "dual_blind": True,
        "note": ("Golden model synthesized from the SPEC ONLY (never reads RTL) -- "
                 "the independent Oracle for scoreboard checking."),
    }

    if out_py:
        op = Path(out_py)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(_emit_scoreboard_py(info, model), encoding="utf-8")
        data["out_py"] = str(op.resolve())
    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_json"] = str(op.resolve())

    return ok_result("gen_golden_model", data)


def _emit_scoreboard_py(info: Dict[str, Any], model: GoldenModel) -> str:
    """Emit a standalone, auditable Python scoreboard module derived from the spec."""
    reset = model.reset_values()
    lines: List[str] = [
        '"""Golden Reference Model / Scoreboard -- SYNTHESIZED FROM SPEC ONLY.',
        "",
        "Dual-blind by construction: this file encodes the expected register behavior",
        "derived from the register spec, and NEVER reads the RTL under test. Use it as",
        "the independent Oracle when checking RTL results, so an RTL bug cannot be",
        "mistaken for correct behavior.",
        '"""',
        "",
        f"DATA_WIDTH = {info['data_width']}",
        f"ADDR_WIDTH = {info['addr_width']}",
        f"MODULE = {info['module']!r}",
        "",
        "# offset -> (name, attr, reset, write_mask)",
        "REGISTERS = {",
    ]
    for name, reg in model.registers.items():
        lines.append(
            f"    0x{reg['offset']:02X}: ({name!r}, {reg['attr']!r}, "
            f"0x{reset[name]:X}, 0x{reg['write_mask']:X}),"
        )
    lines += [
        "}",
        "",
        "",
        "class GoldenModel:",
        '    """Reset / write / read semantics derived from the spec."""',
        "",
        "    def __init__(self):",
        "        self.state = {n: r for (n, a, r, m) in REGISTERS.values()}",
        "",
        "    def reset(self):",
        "        self.state = {n: r for (n, a, r, m) in REGISTERS.values()}",
        "",
        "    def write(self, offset, data):",
        "        ent = REGISTERS.get(offset)",
        "        if ent is None:",
        '            return {"resp": "ERROR", "applied": False}',
        "        name, attr, reset, mask = ent",
        "        before = self.state[name]",
        "        if attr in ('RO', 'RSVD'):",
        '            return {"resp": "OKAY", "applied": False, "value": before}',
        "        if attr == 'W1C':",
        "            self.state[name] = before & ~data",
        "        elif attr == 'W1S':",
        "            self.state[name] = before | (data & mask)",
        "        else:  # RW / WO",
        "            self.state[name] = (data & mask) | (before & ~mask)",
        '        return {"resp": "OKAY", "applied": True, "value": self.state[name]}',
        "",
        "    def read(self, offset):",
        "        ent = REGISTERS.get(offset)",
        "        if ent is None:",
        '            return {"resp": "ERROR", "value": None}',
        "        name = ent[0]",
        '        return {"resp": "OKAY", "value": self.state[name]}',
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys
    from .cli import run_single_tool
    sys.exit(run_single_tool("gen_golden_model"))