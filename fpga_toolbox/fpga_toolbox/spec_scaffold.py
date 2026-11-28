"""Register-spec scaffolding + validation for the Phase 4 spec pipeline (v1.8.0).

Phase 4's pipeline is: **spec → golden model → constrained-random stimulus →
sign-off**. Every one of those tools consumes a ``regfile_spec`` JSON. But starting
a new block meant hand-writing that JSON by hand -- offsets, resets, field bit
ranges, access modes -- which is error-prone and blocks the pipeline at step 0.

``scaffold_spec`` builds a *valid* spec from a minimal register list:
  * auto-assigns word-aligned offsets when not given (addr_width respected);
  * computes each register's ``reset`` from its declared fields (the spec's own
    convention: "reset 由各位域 reset 拼合得出");
  * validates fields don't overlap and stay within ``data_width``;
  * validates access modes against the toolbox's allowed set;
  * reports reserved gaps (which become illegal-address probes downstream).

Validation-only mode (``--check``) audits an existing spec and fails loud on any
violation, so a hand-written spec can be gated before it feeds golden-model/CRV.
Pure Python; no simulator required.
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


ALLOWED_ACCESS = {"RW", "RO", "WO", "W1C", "W1S", "RC", "RSVD"}
FIELD_ACCESS = {"RW", "RO", "WO", "W1C", "W1S", "RC", "RSVD"}


def _to_int(v: Any, default: int = 0) -> int:
    if v is None:
        return default
    if isinstance(v, int):
        return v
    try:
        return int(str(v).strip(), 0)
    except (ValueError, TypeError):
        return default


def _parse_bits(bits: Any, data_width: int) -> Optional[List[int]]:
    """Parse ``"7:0"`` / ``"3"`` into [msb, lsb]; None if malformed."""
    s = str(bits).strip()
    if ":" in s:
        parts = s.split(":", 1)
        try:
            hi, lo = int(parts[0], 0), int(parts[1], 0)
        except ValueError:
            return None
        return [hi, lo]
    try:
        b = int(s, 0)
    except ValueError:
        return None
    return [b, b]


def _reset_from_fields(fields: List[Dict[str, Any]], data_width: int) -> int:
    """OR each field's reset into its bit slice (the spec's reset convention)."""
    total = 0
    for f in fields:
        rng = _parse_bits(f.get("bits"), data_width)
        if not rng:
            continue
        msb, lsb = max(rng), min(rng)
        width = msb - lsb + 1
        freset = _to_int(f.get("reset"), 0) & ((1 << width) - 1)
        total |= freset << lsb
    return total & ((1 << data_width) - 1)


def _validate(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a parsed regfile_spec; return {valid, errors, warnings, info}."""
    errors: List[str] = []
    warnings: List[str] = []
    bus = spec.get("bus", {})
    data_width = _to_int(bus.get("data_width", 32), 32)
    addr_width = _to_int(bus.get("addr_width", 8), 8)
    if data_width % 8:
        errors.append(f"data_width {data_width} is not a multiple of 8.")
    if addr_width < 1:
        errors.append(f"addr_width {addr_width} must be >= 1.")

    regs = spec.get("registers", [])
    if not isinstance(regs, list) or not regs:
        errors.append("registers must be a non-empty list.")
        return {"valid": False, "errors": errors, "warnings": warnings,
                "register_count": 0, "data_width": data_width, "addr_width": addr_width}

    seen_offsets: Dict[int, str] = {}
    seen_names: Dict[str, str] = {}
    word_bytes = data_width // 8

    for r in regs:
        name = r.get("name", "")
        if not name:
            errors.append("a register is missing 'name'.")
            continue
        if name in seen_names:
            errors.append(f"duplicate register name '{name}'.")
        seen_names[name] = name

        offset = _to_int(r.get("offset"), -1)
        if offset < 0:
            errors.append(f"{name}: missing/invalid 'offset'.")
        elif offset in seen_offsets:
            errors.append(f"{name}: offset 0x{offset:X} collides with {seen_offsets[offset]}.")
        elif offset % word_bytes:
            warnings.append(f"{name}: offset 0x{offset:X} is not word-aligned ({word_bytes}B).")
        else:
            seen_offsets[offset] = name

        attr = str(r.get("attr", "RW")).upper()
        if attr not in ALLOWED_ACCESS:
            errors.append(f"{name}: access '{attr}' not in {sorted(ALLOWED_ACCESS)}.")

        fields = r.get("fields") or []
        occupied: List[List[int]] = []
        used_bits = 0
        for f in fields:
            fname = f.get("name", "?")
            facc = str(f.get("access", attr)).upper()
            if facc not in FIELD_ACCESS:
                errors.append(f"{name}.{fname}: field access '{facc}' not allowed.")
            rng = _parse_bits(f.get("bits"), data_width)
            if not rng:
                errors.append(f"{name}.{fname}: invalid 'bits' '{f.get('bits')}'.")
                continue
            msb, lsb = max(rng), min(rng)
            if msb >= data_width:
                errors.append(f"{name}.{fname}: bit {msb} out of range for data_width {data_width}.")
            if lsb > msb:
                errors.append(f"{name}.{fname}: bits '{f.get('bits')}' has lsb > msb.")
            # overlap check
            for om, ol in occupied:
                if not (msb < ol or lsb > om):
                    errors.append(f"{name}.{fname}: bits {msb}:{lsb} overlap a previous field.")
            occupied.append([msb, lsb])
            used_bits += msb - lsb + 1
        if fields and used_bits != data_width:
            warnings.append(f"{name}: fields cover {used_bits}/{data_width} bits (rest implicitly reserved).")

        # If fields are declared but no top-level reset, derive it (spec convention).
        if fields and "reset" not in r:
            derived = _reset_from_fields(fields, data_width)
            r["reset"] = f"0x{derived:08X}"
            warnings.append(f"{name}: reset derived from fields -> 0x{derived:08X}.")

    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "register_count": len(regs), "data_width": data_width, "addr_width": addr_width}


def _auto_offsets(registers: List[Dict[str, Any]], data_width: int) -> List[Dict[str, Any]]:
    """Assign word-aligned offsets to any register missing one."""
    word = max(1, data_width // 8)
    next_off = 0
    for r in registers:
        if r.get("offset") in (None, ""):
            while any(_to_int(x.get("offset"), -1) == next_off for x in registers if x is not r):
                next_off += word
            r["offset"] = f"0x{next_off:02X}"
            next_off += word
    return registers


def tool_scaffold_spec(
    registers: List[Dict[str, Any]],
    module: str = "dut",
    protocol: str = "APB",
    addr_width: int = 8,
    data_width: int = 32,
    out_spec: Optional[str] = None,
    check_only: bool = False,
) -> Dict[str, Any]:
    """Validate a register list and/or scaffold it into a complete regfile_spec."""
    try:
        addr_width = int(addr_width)
        data_width = int(data_width)
    except (TypeError, ValueError):
        return err_result("scaffold_spec", f"addr_width/data_width must be integers, got {addr_width!r}/{data_width!r}")

    if not isinstance(registers, list) or not registers:
        return err_result("scaffold_spec", "registers must be a non-empty list.")

    if not check_only:
        registers = _auto_offsets(registers, data_width)
    spec: Dict[str, Any] = {
        "$schema": "apb-regfile-spec/v2",
        "module": module,
        "bus": {"protocol": protocol, "addr_width": addr_width, "data_width": data_width},
        "registers": registers,
    }
    result = _validate(spec)
    data: Dict[str, Any] = {
        "valid": result["valid"],
        "errors": result["errors"],
        "warnings": result["warnings"],
        "register_count": result["register_count"],
        "data_width": result["data_width"],
        "addr_width": result["addr_width"],
    }
    if not result["valid"]:
        return err_result("scaffold_spec",
                          f"Spec invalid: {len(result['errors'])} error(s).",
                          data=data,
                          diagnostics=[{"severity": "ERROR", "code": "E080", "path": module,
                                        "message": e} for e in result["errors"]])

    if out_spec:
        op = Path(out_spec)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_spec"] = str(op.resolve())
        data["note"] = ("Feed this spec into gen_golden_model / gen_stimulus / validate_contract "
                        "to run the Phase 4 pipeline.")
    return ok_result("scaffold_spec", data)


if __name__ == "__main__":
    import sys
    from .cli import run_single_tool
    sys.exit(run_single_tool("scaffold_spec"))