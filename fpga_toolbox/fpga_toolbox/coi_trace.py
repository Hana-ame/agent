"""Cone-of-Influence (COI) trace: waveform anomaly → RTL root cause (v1.2.0).

Closes the Phase 3 gap the roadmap flags as fpga_toolbox's top moat:
"波形到 RTL 根因回溯断层". ``diagnose_waveform`` can say *where* an anomaly is
(e.g. "t=420 rdata went X"), but in a 5-deep, 10k-line hierarchy a text agent
grepping for the signal name gets lost or fixes the wrong place. This tool
reverse-traces the anomalous signal back to the driving RTL constructs.

How it works (Yosys RTLIL, zero hard dependency):
  1. Read the target RTL through Yosys ``read_verilog -formal`` + ``prep`` and
     dump **RTLIL** — a normalized netlist of cells and wire connections.
  2. Parse the RTLIL into a directed graph: wires ← cells ← input wires.
  3. Walk **backwards** (BFS) from the anomalous signal to collect its full
     cone of influence: every driver cell and every source wire/primary input
     that can affect its value.
  4. Attach human-readable hints (cell type, source line from ``src`` attrs when
     present) so the agent gets "3–5 candidate driver blocks", not the whole repo.

Zero hard dependency: importing never requires Yosys; it is probed at run time and
a missing binary yields a loud, actionable error (never a silent pass).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


# ---------------------------------------------------------------------------
# Toolchain probe
# ---------------------------------------------------------------------------

def probe_coi_env() -> Dict[str, Any]:
    yosys = shutil.which("yosys")
    ver: Optional[str] = None
    if yosys:
        try:
            out = subprocess.run([yosys, "-V"], capture_output=True, text=True, timeout=10, check=False)
            m = re.search(r"Yosys\s+(\S+)", out.stdout + out.stderr)
            ver = m.group(1) if m else "unknown"
        except Exception:
            ver = None
    return {"yosys": {"path": yosys, "version": ver, "available": bool(yosys)}}


# ---------------------------------------------------------------------------
# RTLIL parsing
# ---------------------------------------------------------------------------

# `connect \wire <expr>` and `wire ... \name` and cell declarations.
_RE_CONNECT = re.compile(r"^\s*connect\s+\\(\S+)\s+(.+)$")
_RE_WIRE = re.compile(r"^\s*wire\b.*?\\(\S+)")
_RE_CELL = re.compile(r"^\s*cell\s+(\S+)\s+(\S+)")
_RE_CELL_PORT = re.compile(r"^\s*connect\s+\\(\S+)\s+(.+)$")
_RE_SRC = re.compile(r'\\src\s+"([^"]+)"')
_RE_PARAM_LINE = re.compile(r"^\s*parameter\s+.*$")


def _parse_rtlil(text: str) -> Dict[str, Any]:
    """Parse RTLIL into wires, cells (with input/output wiring), and src lines.

    We only need the structural graph: for each wire, which cell drives it and
    which wires feed that cell. RTLIL cell bodies declare ``connect \\Y ...`` /
    ``connect \\A ...`` etc. per port.
    """
    wires: Dict[str, Dict[str, Any]] = {}       # name -> {src, driven_by}
    cells: Dict[str, Dict[str, Any]] = {}        # cellname -> {type, ports:{dir:name}, src}
    cur_cell: Optional[str] = None
    cur_module = None

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("module"):
            m = re.match(r"module\s+\\(\S+)", line)
            if m:
                cur_module = m.group(1)
            continue
        m_cell = _RE_CELL.match(line)
        if m_cell:
            cur_cell = m_cell.group(2)
            cells[cur_cell] = {"type": m_cell.group(1), "ports": {}, "src": None}
            continue
        if line.startswith("end") and cur_cell:
            cur_cell = None
            continue
        # src attribute lines appear as `attribute \src "file:line"` before a wire/cell
        m_src = re.match(r'\s*attribute\s+\\src\s+"([^"]+)"', line)
        src_hint = m_src.group(1) if m_src else None

        if cur_cell:
            mp = _RE_CELL_PORT.match(line)
            if mp:
                port, expr = mp.group(1), mp.group(2)
                cells[cur_cell]["ports"][port] = expr.strip()
                if src_hint and cells[cur_cell]["src"] is None:
                    cells[cur_cell]["src"] = src_hint
            continue

        m_wire = _RE_WIRE.match(line)
        if m_wire:
            wname = m_wire.group(1)
            entry = wires.setdefault(wname, {"src": None, "width": 1})
            if src_hint:
                entry["src"] = src_hint
            continue
        m_conn = _RE_CONNECT.match(line)
        if m_conn:
            wname = m_conn.group(1)
            entry = wires.setdefault(wname, {"src": None, "width": 1})
            entry["driven_by_expr"] = m_conn.group(2).strip()
            if src_hint and entry["src"] is None:
                entry["src"] = src_hint
            continue

    return {"module": cur_module, "wires": wires, "cells": cells}


def _wire_refs(expr: str) -> List[str]:
    """Extract wire names referenced by an RTLIL expression.

    Matches both public wires (``\\name``, backslash-prefixed) and yosys-internal
    wires (``$auto$async2sync.cc:171:execute$8``, dollar-prefixed). Internal wires
    MUST be followed too -- after ``async2sync``/``opt_clean`` the FF output and
    mux outputs are often ``$auto$...`` intermediates, and skipping them breaks the
    cone mid-chain. Names run to the next whitespace, so ``$`` and ``.`` inside a
    name are preserved.
    """
    return list(dict.fromkeys(re.findall(r"[\\$]([A-Za-z_][\S]*)", expr)))


def _build_driver_graph(rtlil: Dict[str, List[str]], rtlil_meta: Dict[str, Any]) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Return (wire -> [upstream wires], wire -> driving cell name).

    A cell drives a wire when that wire appears on one of the cell's ports and is
    not referenced on any *other* cell's port (the "appears once = output" rule).
    This is more robust than hardcoding port names (Y/Q/...), because yosys emits
    intermediate wires like ``$0\\tmp[7:0]`` as a mux output whose port isn't Y.
    Also resolves top-level ``connect`` (continuous assigns).
    """
    cells = rtlil_meta["cells"]
    # Count, per wire, how many cell ports reference it. A wire referenced by
    # exactly one cell is that cell's output; referenced by 2+ cells it's a bus
    # tapped by a consumer (the producer cell still counts its own reference).
    port_refs: Dict[str, List[Tuple[str, str]]] = {}
    for cname, c in cells.items():
        for port, expr in c["ports"].items():
            for w in _wire_refs(expr):
                port_refs.setdefault(w, []).append((cname, port))

    upstream: Dict[str, List[str]] = {}
    driver_cell: Dict[str, str] = {}

    # RTLIL cell output ports. Y = combinational output, Q = FF output. Everything
    # else (A/B/S/CLK/D/SRST/...) is an input. Keying off the *port name* is far
    # more reliable than "exact expr match", because a wire can be an exact input
    # (A) on one cell and the exact output (Y) on another.
    OUTPUT_PORTS = {"Y", "Q"}

    for wname, refs in port_refs.items():
        if not refs:
            continue
        # The driving cell is the one whose *output* port (Y/Q) produces this wire.
        drivers = [(cn, port) for cn, port in refs if port in OUTPUT_PORTS]
        if not drivers:
            continue  # wire is only ever an input -> primary input, no drivers
        cn, port = drivers[0]
        driver_cell[wname] = cn
        # Inputs = wires referenced on the driver's OTHER (non-output) ports.
        ins: List[str] = []
        seen = set()
        for p, expr in cells[cn]["ports"].items():
            if p == port:
                continue
            for iw in _wire_refs(expr):
                if iw != wname and iw not in seen:
                    ins.append(iw)
                    seen.add(iw)
        upstream[wname] = ins

    # top-level `connect` (continuous assigns outside cells)
    for wname, meta in rtlil_meta["wires"].items():
        expr = meta.get("driven_by_expr")
        if not expr:
            continue
        refs = _wire_refs(expr)
        upstream.setdefault(wname, [])
        seen = set(upstream[wname])
        for iw in refs:
            if iw != wname and iw not in seen:
                upstream[wname].append(iw)
                seen.add(iw)
    return upstream, driver_cell


# ---------------------------------------------------------------------------
# Backward BFS = cone of influence
# ---------------------------------------------------------------------------

def cone_of_influence(
    upstream: Dict[str, List[str]],
    driver_cell: Dict[str, str],
    rtlil: Dict[str, Any],
    root: str,
    max_depth: int = 8,
) -> Dict[str, Any]:
    """BFS backwards from ``root`` collecting the wires/cells that influence it."""
    visited: Set[str] = set()
    layers: List[List[str]] = []
    frontier = [root]
    depth = 0
    while frontier and depth < max_depth:
        nxt: List[str] = []
        layer: List[str] = []
        for w in frontier:
            if w in visited:
                continue
            visited.add(w)
            layer.append(w)
            for up in upstream.get(w, []):
                if up not in visited:
                    nxt.append(up)
        if layer:
            layers.append(sorted(layer))
        frontier = nxt
        depth += 1

    # Cells in the cone + their src lines.
    cone_cells: List[Dict[str, str]] = []
    for w in visited:
        cn = driver_cell.get(w)
        if cn and cn in rtlil["cells"]:
            c = rtlil["cells"][cn]
            cone_cells.append({
                "cell": cn, "type": c["type"], "drives": w,
                "src": c.get("src"),
            })
    # Primary inputs = cone wires with no upstream of their own.
    primary_inputs = sorted(w for w in visited if not upstream.get(w))
    return {
        "root": root,
        "layers": layers,
        "depth_reached": len(layers),
        "cone_wires": sorted(visited),
        "cone_size": len(visited),
        "driver_cells": cone_cells,
        "primary_inputs": primary_inputs,
    }


# ---------------------------------------------------------------------------
# RTLIL dump (Yosys)
# ---------------------------------------------------------------------------

def _dump_rtlil(rtl_file: Path, top: Optional[str], yosys: str, timeout_sec: int) -> Dict[str, Any]:
    rtl_arg = str(rtl_file.resolve())
    script = (
        f"read_verilog -formal -sv {rtl_arg}\n"
        + (f"hierarchy -top {top}\n" if top else "hierarchy -auto-top\n")
        + "prep\n"
        + "async2sync\n"
        + "opt_clean\n"
        + "write_rtlil\n"
    )
    with tempfile.TemporaryDirectory(prefix="fpga_coi_") as td:
        s = Path(td) / "coi.ys"
        s.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run([yosys, "-s", str(s)], capture_output=True, text=True,
                                  timeout=timeout_sec, check=False)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"yosys exceeded {timeout_sec}s"}
        # write_rtlil prints the IR to stdout
        out = proc.stdout
        m = re.search(r"^\s*write_rtlil.*?--.*?$(.*?)(?:End of script|\Z)", proc.stdout + proc.stderr,
                      re.S | re.M)
        il = m.group(1) if m else out
        if "module \\" not in il and "module " not in il:
            return {"ok": False, "error": "yosys produced no RTLIL; check the RTL compiles.",
                    "log_tail": (proc.stdout + proc.stderr)[-1500:]}
        return {"ok": True, "rtlil": il}


# ---------------------------------------------------------------------------
# Tool entry
# ---------------------------------------------------------------------------

def tool_trace_cone(
    rtl_file: str,
    signal: str,
    top: Optional[str] = None,
    max_depth: int = 8,
    timeout_sec: int = 120,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Reverse-trace an anomalous ``signal`` back to its RTL drivers (Cone of Influence)."""
    try:
        max_depth = int(max_depth)
        timeout_sec = int(timeout_sec)
    except (TypeError, ValueError):
        return err_result("trace_cone", f"max_depth/timeout_sec must be integers, got {max_depth!r}/{timeout_sec!r}")

    env = probe_coi_env()
    if not env["yosys"]["available"]:
        return err_result(
            "trace_cone", "Yosys not found on PATH -- required to build the signal dependency graph.",
            diagnostics=[{"severity": "ERROR", "code": "E060", "path": "coi_env.yosys",
                          "message": "Install Yosys to run Cone-of-Influence traces."}],
        )
    p = Path(rtl_file)
    if not p.is_file():
        return err_result("trace_cone", f"RTL file not found: {rtl_file}")

    dumped = _dump_rtlil(p, top, env["yosys"]["path"], timeout_sec)
    if not dumped.get("ok"):
        return err_result("trace_cone", dumped.get("error", "RTLIL dump failed."),
                          data={"log_tail": dumped.get("log_tail")})

    rtlil = _parse_rtlil(dumped["rtlil"])
    upstream, driver_cell = _build_driver_graph(rtlil, rtlil)

    sig = signal.lstrip("\\").split(".")[-1]
    if sig not in upstream:
        # A driven wire always has upstream drivers. No entry => primary input
        # (or typo) with an empty cone -- report loudly rather than returning a
        # trivial single-node "cone" that looks like a result but proves nothing.
        known = sorted(upstream.keys())
        return err_result(
            "trace_cone",
            f"Signal '{signal}' has no drivers in the design (it may be a primary input or typo).",
            data={"rtl_file": str(p.resolve()), "signal": sig, "traceable_signals": known[:80],
                  "traceable_count": len(known)},
            diagnostics=[{"severity": "WARNING", "code": "W210", "path": p.name,
                          "message": f"'{sig}' not found as a driven wire; primary inputs have no cone."}],
        )

    cone = cone_of_influence(upstream, driver_cell, rtlil, sig, max_depth=max_depth)
    data: Dict[str, Any] = {
        "rtl_file": str(p.resolve()),
        "top": top or rtlil["module"],
        "signal": sig,
        "formal_env": env,
        "cone": cone,
        "summary": _summarize_cone(cone, sig),
    }
    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_json"] = str(op.resolve())
    return ok_result("trace_cone", data)


def _summarize_cone(cone: Dict[str, Any], sig: str) -> str:
    n_cells = len(cone["driver_cells"])
    n_inputs = len(cone["primary_inputs"])
    cells = ", ".join(f"{c['type']}(→{c['drives']})" for c in cone["driver_cells"][:5])
    return (f"Signal '{sig}' depends on {cone['cone_size']} wires across "
            f"{cone['depth_reached']} levels: {n_cells} driver cell(s) [{cells}] "
            f"and {n_inputs} primary input(s) {cone['primary_inputs'][:8]}.")


if __name__ == "__main__":
    import sys
    from .cli import run_single_tool
    sys.exit(run_single_tool("trace_cone"))