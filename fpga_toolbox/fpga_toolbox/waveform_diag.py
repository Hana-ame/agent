"""Tool 13: Waveform diagnosis over VCD/.vcd.gz/FST dumps (v0.7.8 diagnose_waveform).

Bridges simulation capture to text-agent-readable root-cause summaries:

  * ``first X after reset`` -- unknown-value propagation with a reset-window filter, so
    the X state that legitimately exists before/at reset release is not mistaken for a
    real X bug (the classic "first_x reports t=0" false positive).
  * protocol deadlock detection -- AXI4-Lite / AXI handshake stuck-valid, AXI4-Stream
    stuck-valid, APB stuck-PSEL, and AHB-Lite (HTRANS non-IDLE while HREADY held low).
  * format interop -- transparently streams ``.vcd.gz`` and, when ``fst2vcd`` is on
    PATH, temporarily translates ``.fst`` so Verilator's default ``--trace-fst`` dumps
    close the loop with this tool.
  * signal slicing -- a compact Markdown + ASCII waveform slice over a caller-supplied
    time window and signal list, so a text agent can actually read local timing.

All value decoding is lazy (per-signal change lists), so a large dump costs memory
proportional to the number of transitions, not the number of timestamps.
"""

from __future__ import annotations

import gzip
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


# Reset signal candidates: base-name -> active_low (released when the value reads '1').
RESET_ACTIVE_LOW = (
    "rst_n", "rstn", "reset_n", "resetn", "aresetn", "presetn", "rstni",
    "rst_i_n", "sys_rst_n", "p_rst_n",
)
RESET_ACTIVE_HIGH = (
    "rst", "reset", "areset", "preset", "sys_rst", "core_rst",
)
# Clock candidates used to infer the period when converting cycles <-> time units.
CLOCK_CANDIDATES = ("clk", "aclk", "pclk", "hclk", "sclk", "clock", "sys_clk", "core_clk")

# Handshake families: (label, valid_signal, ready_signal). Detects valid stuck high
# while ready stays low (a master waiting forever on a non-responsive slave/peer).
AXI_HANDSHAKES: Tuple[Tuple[str, str, str], ...] = (
    ("axi_aw", "awvalid", "awready"),
    ("axi_w", "wvalid", "wready"),
    ("axi_b", "bvalid", "bready"),
    ("axi_ar", "arvalid", "arready"),
    ("axi_r", "rvalid", "rready"),
)
AXIS_HANDSHAKES: Tuple[Tuple[str, str, str], ...] = (
    ("axis_t", "tvalid", "tready"),
)
# APB: psel+penable held while pready stays low (stuck wait states).
# AHB-Lite: HTRANS non-IDLE while HREADY held low.
APB_DEADLOCK = ("apb", "penable", "pready", ("psel",))
AHB_DEADLOCK = ("ahb", "htrans", "hready", ())

_UNKNOWN_CHARS = set("xXzZ")
# HTRANS[1:0] binary encodings: 00=IDLE, 10=NONSEQ, 11=SEQ (kept for documentation;
# the live check treats any non-zero value as a non-IDLE transfer).

# Value-change patterns. Scalar ids follow the value with no separator ("0clk");
# vector ids are space-separated ("b1010 dbus"); some dumpers emit bare unknown
# vectors ("xxxxxxxx dbus"). Applied per line so several changes packed onto one
# line after a `#time` (e.g. "#50 0clk 1awvalid 0awready") are all captured.
_RE_SCALAR_CHANGE = re.compile(r"(?<![0-9A-Za-z_])([01])([A-Za-z_][0-9A-Za-z_.\[\]$]*)")
_RE_VECTOR_CHANGE = re.compile(r"(?<![0-9A-Za-z_])[bB]\s*([01xXzZ]+)\s+([A-Za-z_][0-9A-Za-z_.\[\]$]*)")
_RE_BARE_UNKNOWN = re.compile(r"(?<![0-9A-Za-z_])([xXzZ]+)\s+([A-Za-z_][0-9A-Za-z_.\[\]$]*)")


# --------------------------------------------------------------------------- I/O


def _detect_format(path: Path) -> str:
    """Classify a dump by its full filename suffix, not Path.suffix.

    ``Path("x.vcd.gz").suffix`` returns ``".gz"`` only, so a naive
    ``suffix in (..., ".vcd.gz")`` check is a dead branch that can never match
    (exactly the drift this module was written to fix). We match on the whole
    lowercased name.
    """
    name = path.name.lower()
    if name.endswith(".vcd.gz") or name.endswith(".vcd"):
        return "vcd"
    if name.endswith(".fst"):
        return "fst"
    if name.endswith(".gz"):
        return "vcd"  # a gz whose stem is not .vcd is still assumed VCD content
    return "vcd"


def _open_text(path: Path):
    """Open a dump as a text stream, transparently decompressing gzip."""
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _maybe_translate_fst(path: Path) -> Tuple[Optional[Path], Optional[str]]:
    """Translate .fst to VCD via fst2vcd if available.

    Returns (vcd_path, None) on success -- the caller owns/streams the temp file
    -- or (None, message) when fst2vcd is missing or fails. The temp file is
    cleaned up by the caller after parsing.
    """
    fst2vcd = shutil.which("fst2vcd")
    if not fst2vcd:
        return None, (
            ".fst dump supplied but 'fst2vcd' was not found on PATH. "
            "Install GTKWave's fst2vcd, or re-dump with --trace-vcd, to diagnose FST waveforms."
        )
    tmp = tempfile.NamedTemporaryFile(prefix="fst2vcd_", suffix=".vcd", delete=False)
    tmp.close()
    try:
        # fst2vcd reads stdin, writes stdout.
        with path.open("rb") as fin, open(tmp.name, "wb") as fout:
            proc = subprocess.run([fst2vcd], stdin=fin, stdout=fout, stderr=subprocess.PIPE, check=False)
    except Exception as exc:  # pragma: no cover - defensive
        Path(tmp.name).unlink(missing_ok=True)
        return None, f"fst2vcd failed to run: {exc}"
    if proc.returncode != 0 or Path(tmp.name).stat().st_size == 0:
        msg = (proc.stderr or b"").decode("utf-8", "replace")[:300]
        Path(tmp.name).unlink(missing_ok=True)
        return None, f"fst2vcd exited with {proc.returncode}: {msg or 'empty VCD produced'}"
    return Path(tmp.name), None


# ------------------------------------------------------------------- VCD parsing


def parse_vcd(handle) -> Dict[str, Any]:
    """Parse a VCD text stream into per-signal change lists and metadata.

    Returns a dict with ``signals`` (id -> {name, width, changes}), ``time_scale``,
    and ``max_time``. Values are stored as strings exactly as dumped, so 'x'/'z'
    unknown states survive round-trip for the reset-window filter.
    """
    signals: Dict[str, Dict[str, Any]] = {}
    time_scale = ""
    max_time = 0
    cur_time = 0
    in_header = True
    in_dumpvars = False

    for raw in handle:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("$comment"):
            # Skip comment blocks which may contain arbitrary text (including
            # lines that look like value changes).
            while line.find("$end") == -1:
                try:
                    line = next(handle).strip()
                except StopIteration:
                    return {"signals": signals, "time_scale": time_scale, "max_time": max_time}
            continue
        if line.startswith("#"):
            # `#10` or `#10 0clk 1awvalid` (compact dumps put changes on the same line)
            m_time = re.match(r"#(\d+)", line)
            if m_time:
                cur_time = int(m_time.group(1))
                max_time = max(max_time, cur_time)
            rest = line[m_time.end():] if m_time else ""
            # Fall through to process any value changes after the timestamp.
            if not rest.strip():
                continue
            line = rest.strip()
        elif line.startswith("$"):
            tok = line.split()
            kw = tok[0]
            if kw == "$timescale":
                time_scale = " ".join(tok[1:])
            elif kw == "$scope" or kw == "$upscope" or kw == "$enddefinitions":
                if kw == "$enddefinitions":
                    in_header = False
                continue
            elif kw == "$dumpvars" or kw == "$dumpall":
                in_dumpvars = True
                continue
            elif kw == "$end":
                in_dumpvars = False
                continue
            elif kw == "$var":
                # $var <type> <width> <id> <name> [<index>] $end
                try:
                    width = int(tok[2])
                    sig_id = tok[3]
                    sig_name = tok[4]
                except (IndexError, ValueError):
                    continue
                # Keep the full hierarchical name if the dumper collapsed scopes.
                entry = signals.setdefault(sig_id, {"name": sig_name, "width": width, "changes": []})
                # If the same id is re-declared (rare), keep the first name.
                continue
            else:
                # Unknown keyword ($dumpoff, $dumpon, $realtime, ...) -- skip to $end.
                if not line.endswith("$end"):
                    continue
                continue
            continue
        # ---- value change section ----
        # Handles all three common VCD forms, including several changes packed onto
        # one line after a `#time`:
        #   scalar:  0clk  /  1rst_n
        #   vector:  b1010 dbus   (or B1010 dbus)
        #   bare unknown vector (some dumpers):  xxxxxxxx dbus
        for _m in _RE_SCALAR_CHANGE.finditer(line):
            _append_change(signals, _m.group(2), _m.group(1), cur_time)
        for _m in _RE_VECTOR_CHANGE.finditer(line):
            _append_change(signals, _m.group(2), _m.group(1), cur_time)
        for _m in _RE_BARE_UNKNOWN.finditer(line):
            _append_change(signals, _m.group(2), _m.group(1), cur_time)

    return {"signals": signals, "time_scale": time_scale, "max_time": max_time}


def _append_change(signals: Dict[str, Dict[str, Any]], sig_id: str, value: str, t: int) -> None:
    changes = signals.get(sig_id, {}).get("changes")
    if changes is None:
        return
    changes.append((t, value))


def _signal_index(parsed: Dict[str, Any], name: str) -> Optional[str]:
    """Resolve a (possibly hierarchical / basename) signal name to its VCD id."""
    target = name.lower()
    base = target.split(".")[-1]
    # Exact full-name match first.
    for sig_id, meta in parsed["signals"].items():
        if meta["name"].lower() == target:
            return sig_id
    # Then basename match (last path component).
    for sig_id, meta in parsed["signals"].items():
        if meta["name"].lower().split(".")[-1] == base:
            return sig_id
    return None


# -------------------------------------------------------------- value resolution


def _is_unknown(value: str) -> bool:
    if not value:
        return False
    if value[0] in _UNKNOWN_CHARS and len(value) == 1:
        return True
    # vector containing any unknown bit
    return any(ch in _UNKNOWN_CHARS for ch in value)


def _state_at(changes: Sequence[Tuple[int, str]], t: int) -> Optional[str]:
    """Value of a signal at time ``t`` given its (time, value) change list."""
    last: Optional[str] = None
    for ct, val in changes:
        if ct <= t:
            last = val
        else:
            break
    return last


def _hold_start(
    changes: Sequence[Tuple[int, str]],
    predicate,
    min_duration: int,
    max_time: Optional[int] = None,
) -> Optional[int]:
    """Earliest t where predicate becomes true and stays true for min_duration.

    A value still held at the end of the dump (no closing change event) counts as
    held to ``max_time`` -- that is precisely the "stuck until end of sim" deadlock
    signature, which would otherwise be missed whenever the signal never toggles
    again after getting stuck.
    """
    n = len(changes)
    for i, (ct, val) in enumerate(changes):
        if predicate(val):
            end = changes[i + 1][0] if i + 1 < n else max_time
            if end is not None and (end - ct) >= min_duration:
                return ct
    return None


def _first_unknown_after(changes: Sequence[Tuple[int, str]], t_release: int) -> Optional[Tuple[int, str]]:
    for ct, val in changes:
        if ct >= t_release and _is_unknown(val):
            return (ct, val)
    return None


def _infer_period(parsed: Dict[str, Any], clock_name: Optional[str]) -> Optional[int]:
    """Average half-period of the identified clock, in time units."""
    candidates: List[str] = [clock_name] if clock_name else list(CLOCK_CANDIDATES)
    for cname in candidates:
        if not cname:
            continue
        sig_id = _signal_index(parsed, cname)
        if not sig_id:
            continue
        edges = [t for t, v in parsed["signals"][sig_id]["changes"] if v in ("0", "1")]
        if len(edges) >= 4:
            gaps = [b - a for a, b in zip(edges, edges[1:]) if b > a]
            if gaps:
                return sum(gaps) // len(gaps)
    return None


def _cycles_to_time(parsed: Dict[str, Any], cycles: int, clock: Optional[str]) -> int:
    period = _infer_period(parsed, clock)
    if period:
        return max(1, cycles * period)
    # No clock found: fall back to raw time units so detection still runs.
    return max(1, cycles)


# ------------------------------------------------------------- reset-window logic


def _find_reset(parsed: Dict[str, Any], reset_names: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Locate a reset signal and its release time.

    Prefers explicit ``reset_names`` from the caller, then the well-known active-low
    candidates (rst_n/aresetn/presetn/...), then active-high. Release time is the first
    time the reset is deasserted (active-low -> first '1', active-high -> first '0').
    """
    ordered: List[Tuple[str, bool]] = []
    for rn in reset_names:
        base = rn.lower().split(".")[-1]
        active_low = base.endswith("_n") or base.endswith("n") and not base.isdigit()
        ordered.append((rn, active_low))
    for rn in RESET_ACTIVE_LOW:
        ordered.append((rn, True))
    for rn in RESET_ACTIVE_HIGH:
        ordered.append((rn, False))

    for name, active_low in ordered:
        sig_id = _signal_index(parsed, name)
        if not sig_id:
            continue
        changes = parsed["signals"][sig_id]["changes"]
        release_val = "1" if active_low else "0"
        for t, v in changes:
            if v == release_val:
                return {
                    "name": parsed["signals"][sig_id]["name"],
                    "active_low": active_low,
                    "release_time": t,
                    "detected_via": name,
                }
        # Reset present but never released within the dump.
        return {
            "name": parsed["signals"][sig_id]["name"],
            "active_low": active_low,
            "release_time": None,
            "detected_via": name,
            "note": "reset asserted but never released within the dump window",
        }
    return None


# ----------------------------------------------------------- protocol deadlock


def _deadlock_scan(
    parsed: Dict[str, Any],
    families: Sequence[Tuple[str, str, str]],
    deadlocks: List[Dict[str, Any]],
    t_release: Optional[int],
    cycle_time: int,
    timeout_cycles: int,
    max_time: Optional[int] = None,
) -> None:
    for label, valid, ready in families:
        v_id = _signal_index(parsed, valid)
        r_id = _signal_index(parsed, ready)
        if not v_id:
            continue
        v_changes = parsed["signals"][v_id]["changes"]
        r_changes = parsed["signals"][r_id]["changes"] if r_id else []
        start = _hold_start(v_changes, lambda v: v == "1", cycle_time * timeout_cycles, max_time)
        if start is None:
            continue
        if t_release is not None and start < t_release:
            continue  # stuck handshake during/before reset is not a live deadlock
        ready_val = _state_at(r_changes, start) if r_changes else None
        deadlocks.append(
            {
                "family": label,
                "valid": parsed["signals"][v_id]["name"],
                "ready": parsed["signals"][r_id]["name"] if r_id else None,
                "stuck_since_time": start,
                "ready_at_stuck": ready_val,
                "timeout_cycles": timeout_cycles,
                "detail": (
                    f"{parsed['signals'][v_id]['name']} stuck high from t={start} while "
                    f"{parsed['signals'][r_id]['name'] if r_id else '<absent>'}"
                    f"={ready_val if ready_val is not None else '<absent>'} (>{timeout_cycles} cycles)"
                ),
            }
        )


def _ctrl_deadlock_scan(
    parsed: Dict[str, Any],
    label: str,
    ctrl: str,
    ready: str,
    extra_required: Sequence[str],
    deadlocks: List[Dict[str, Any]],
    t_release: Optional[int],
    cycle_time: int,
    timeout_cycles: int,
    max_time: Optional[int] = None,
) -> None:
    c_id = _signal_index(parsed, ctrl)
    r_id = _signal_index(parsed, ready)
    if not c_id:
        return
    c_changes = parsed["signals"][c_id]["changes"]
    r_changes = parsed["signals"][r_id]["changes"] if r_id else []
    extra_ids = [(_signal_index(parsed, e), e) for e in extra_required]

    def predicate(val: str) -> bool:
        if ctrl == "htrans":
            # HTRANS[1:0]: 00=IDLE, 10=NONSEQ, 11=SEQ. Accept any encoding whose
            # active (non-zero/unknown) bits indicate a non-IDLE transfer, so the
            # check works regardless of whether the dumper recorded HTRANS as a
            # 1-bit or 2-bit vector.
            v = val.strip().lower()
            return v not in ("0", "00", "")
        return val == "1"

    start = _hold_start(c_changes, predicate, cycle_time * timeout_cycles, max_time)
    if start is None:
        return
    if t_release is not None and start < t_release:
        return
    # Extra gating signals (e.g. psel) must also be active at the stuck instant.
    for eid, ename in extra_ids:
        if not eid:
            continue
        gate = _state_at(parsed["signals"][eid]["changes"], start)
        if gate != "1":
            return
    ready_val = _state_at(r_changes, start) if r_changes else None
    deadlocks.append(
        {
            "family": label,
            "ctrl": parsed["signals"][c_id]["name"],
            "ready": parsed["signals"][r_id]["name"] if r_id else None,
            "stuck_since_time": start,
            "ctrl_at_stuck": _state_at(c_changes, start),
            "ready_at_stuck": ready_val,
            "timeout_cycles": timeout_cycles,
            "detail": (
                f"{label.upper()}: {parsed['signals'][c_id]['name']}"
                f"={_state_at(c_changes, start)} held from t={start} while "
                f"{parsed['signals'][r_id]['name'] if r_id else '<absent>'}"
                f"={ready_val if ready_val is not None else '<absent>'} (>{timeout_cycles} cycles)"
            ),
        }
    )


def detect_deadlocks(
    parsed: Dict[str, Any],
    protocols: Sequence[str],
    t_release: Optional[int],
    clock: Optional[str],
    timeout_cycles: int,
) -> List[Dict[str, Any]]:
    """Scan the requested protocol families for stuck handshakes."""
    cycle_time = _cycles_to_time(parsed, 1, clock)
    max_time = parsed.get("max_time")
    deadlocks: List[Dict[str, Any]] = []
    pset = {p.lower() for p in protocols}
    if "axi4_lite" in pset or "axi4" in pset or "axi" in pset or "all" in pset:
        _deadlock_scan(parsed, AXI_HANDSHAKES, deadlocks, t_release, cycle_time, timeout_cycles, max_time)
    if "axi4_stream" in pset or "axis" in pset or "all" in pset:
        _deadlock_scan(parsed, AXIS_HANDSHAKES, deadlocks, t_release, cycle_time, timeout_cycles, max_time)
    if "apb" in pset or "all" in pset:
        _ctrl_deadlock_scan(parsed, *APB_DEADLOCK, deadlocks, t_release, cycle_time, timeout_cycles, max_time)
    if "ahb_lite" in pset or "ahb" in pset or "all" in pset:
        _ctrl_deadlock_scan(parsed, *AHB_DEADLOCK, deadlocks, t_release, cycle_time, timeout_cycles, max_time)
    return deadlocks


# --------------------------------------------------------------- signal slicing


def _render_ascii(rows: List[Tuple[str, List[str]]], step_names: List[str]) -> str:
    """Render a GTKWave-style ASCII waveform for the sampled slice."""
    width = max(56, len(step_names) * 7)
    lines: List[str] = []
    header = "  t".ljust(10) + "".join(s.rjust(7) for s in step_names)
    lines.append(header)
    for sig, cells in rows:
        prev: Optional[str] = None
        buf: List[str] = []
        for val in cells:
            if val is None:
                buf.append("~")
            elif val == prev:
                buf.append("-" if val in ("0", "1") else "=")
            else:
                buf.append(val if len(val) == 1 else val[0].upper())
            prev = val
        chars = "".join(buf)[:width]
        lines.append(f"{sig:<24}|{chars}")
    return "\n".join(lines)


def export_slice(
    parsed: Dict[str, Any],
    signals: Sequence[str],
    t0: int,
    t1: int,
    samples: int = 16,
) -> Dict[str, Any]:
    """Build a compact Markdown + ASCII slice of ``signals`` over ``[t0, t1]``."""
    resolved: List[Tuple[str, Optional[str]]] = []
    for s in signals:
        resolved.append((s, _signal_index(parsed, s)))

    # Sample grid plus exact edge timestamps inside the window.
    span = max(1, t1 - t0)
    step = max(1, span // max(1, samples - 1))
    grid = [t0 + i * step for i in range(samples) if t0 + i * step <= t1]
    edges = sorted({t for _, sid in resolved if sid for t, _ in parsed["signals"][sid]["changes"] if t0 <= t <= t1})
    stamps = sorted(set(grid) | set(edges))
    if not stamps:
        stamps = [t0]

    md_rows: List[str] = []
    ascii_rows: List[Tuple[str, List[str]]] = []
    for name, sid in resolved:
        changes = parsed["signals"][sid]["changes"] if sid else []
        vals = [_state_at(changes, t) for t in stamps]
        md_rows.append("| `" + name + "` | " + " | ".join(v if v is not None else "-" for v in vals) + " |")
        ascii_rows.append((name, vals))

    table = "| signal | " + " | ".join(str(t) for t in stamps) + " |\n"
    table += "|---" * (len(stamps) + 1) + "|\n"
    table += "\n".join(md_rows)
    ascii_wave = _render_ascii(ascii_rows, [str(t) for t in stamps])

    md = ["### Waveform slice", "", f"- window: t=[{t0}, {t1}]  ({len(stamps)} sample points)", "", table, "", "```", ascii_wave, "```"]
    return {"markdown": "\n".join(md), "ascii": ascii_wave, "timestamps": stamps, "window": [t0, t1]}


# ------------------------------------------------------------------- tool entry


def tool_diagnose_waveform(
    waveform_path: str,
    protocols: Optional[List[str]] = None,
    reset_signals: Optional[List[str]] = None,
    clock_signal: Optional[str] = None,
    timeout_cycles: int = 100,
    detect_first_x: bool = True,
    max_x_signals: int = 12,
    slice_signals: Optional[List[str]] = None,
    slice_window: Optional[List[int]] = None,
    slice_samples: int = 16,
) -> Dict[str, Any]:
    """Diagnose a simulation waveform dump (VCD / .vcd.gz / FST)."""
    try:
        timeout_cycles = int(timeout_cycles)
    except (TypeError, ValueError):
        return err_result("diagnose_waveform", f"timeout_cycles must be an integer, got {timeout_cycles!r}")

    p = Path(waveform_path)
    if not p.is_file():
        return err_result("diagnose_waveform", f"Waveform file not found: {waveform_path}")

    fmt = _detect_format(p)
    tmp_vcd: Optional[Path] = None
    try:
        if fmt == "fst":
            translated, msg = _maybe_translate_fst(p)
            if translated is None:
                return err_result("diagnose_waveform", msg or "FST translation failed.")
            tmp_vcd = translated
            source = translated
            format_note = f"fst translated to VCD via fst2vcd"
        else:
            source = p
            format_note = "vcd.gz streamed" if p.name.lower().endswith(".gz") else "vcd"

        with _open_text(source) as handle:
            parsed = parse_vcd(handle)
    except Exception as exc:
        return err_result("diagnose_waveform", f"Failed to parse waveform: {exc}")
    finally:
        if tmp_vcd is not None:
            Path(tmp_vcd).unlink(missing_ok=True)

    signals = parsed["signals"]
    if not signals:
        return err_result(
            "diagnose_waveform",
            "No signals parsed from waveform (empty or non-VCD content).",
            diagnostics=[{"severity": "ERROR", "code": "W200", "path": waveform_path, "message": "VCD header contained no $var declarations."}],
        )

    protocols = list(protocols) if protocols else ["all"]
    reset_info = _find_reset(parsed, reset_names=list(reset_signals) if reset_signals else [])
    t_release = reset_info["release_time"] if reset_info else None

    # --- first-X after reset ---
    x_findings: List[Dict[str, Any]] = []
    pre_reset_x = 0
    if detect_first_x:
        for sig_id, meta in signals.items():
            changes = meta["changes"]
            if not changes:
                continue
            first_unknown = _first_unknown_after(changes, t_release if t_release is not None else 0)
            if first_unknown:
                x_findings.append(
                    {
                        "signal": meta["name"],
                        "time": first_unknown[0],
                        "value": first_unknown[1],
                        "width": meta["width"],
                    }
                )
            # Count unknown values present strictly before reset release. This
            # includes the initial dumpvars state (e.g. a bus held X from t=0 with
            # no further change), so "the design starts unknown but is reset clean"
            # is distinguished from a post-release X propagation.
            if t_release is not None:
                pre_reset_x += sum(1 for t, v in changes if t < t_release and _is_unknown(v))
            else:
                pre_reset_x += sum(1 for _, v in changes if _is_unknown(v))
        x_findings.sort(key=lambda f: (f["time"], f["signal"]))
        x_findings = x_findings[:max_x_signals]

    # --- protocol deadlocks ---
    deadlocks = detect_deadlocks(parsed, protocols, t_release, clock_signal, timeout_cycles)

    data: Dict[str, Any] = {
        "waveform": str(p.resolve()),
        "format": fmt,
        "format_note": format_note,
        "time_scale": parsed["time_scale"],
        "max_time": parsed["max_time"],
        "signal_count": len(signals),
        "reset": reset_info,
        "reset_release_time": t_release,
        "pre_reset_unknown_transitions": pre_reset_x,
        "first_x_after_reset": x_findings,
        "first_x_count": len(x_findings),
        "deadlocks": deadlocks,
        "deadlock_count": len(deadlocks),
    }

    # --- optional slice ---
    if slice_signals:
        win = list(slice_window) if slice_window else [0, parsed["max_time"]]
        if len(win) != 2:
            return err_result("diagnose_waveform", "slice_window must be [t0, t1].")
        data["slice"] = export_slice(parsed, slice_signals, int(win[0]), int(win[1]), slice_samples)

    diagnostics: List[Dict[str, Any]] = []
    for d in deadlocks:
        diagnostics.append(
            {
                "severity": "ERROR",
                "code": {"ahb": "W205", "apb": "W204"}.get(d["family"], "W203"),
                "path": d.get("ctrl") or d.get("valid"),
                "message": d["detail"],
            }
        )
    for x in x_findings:
        diagnostics.append(
            {
                "severity": "WARNING",
                "code": "W201",
                "path": x["signal"],
                "message": f"first unknown value after reset release at t={x['time']} ({x['value']}).",
            }
        )

    return ok_result("diagnose_waveform", data, diagnostics=diagnostics)


if __name__ == "__main__":
    import sys

    from .cli import run_single_tool

    sys.exit(run_single_tool("diagnose_waveform"))
