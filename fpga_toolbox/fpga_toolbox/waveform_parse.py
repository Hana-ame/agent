"""Waveform dump I/O + VCD parsing (split out of waveform_diag.py, v1.15.0).

Owns the *parsing* layer of ``diagnose_waveform``:
  * format detection (VCD / .vcd.gz / FST) and transparent gzip streaming,
  * optional ``.fst`` -> VCD translation via ``fst2vcd``,
  * ``parse_vcd`` -- the VCD text-stream parser (scalar / vector / bare-unknown
    value changes, including several packed onto one line after a ``#time``),
  * ``_is_unknown`` value-resolution helper.

Pure parsing: no diagnosis logic, no protocol rules, no deadlock scanning.
Zero hard dependency.
"""

from __future__ import annotations

import gzip
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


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


def _is_unknown(value: str) -> bool:
    if not value:
        return False
    if value[0] in _UNKNOWN_CHARS and len(value) == 1:
        return True
    # vector containing any unknown bit
    return any(ch in _UNKNOWN_CHARS for ch in value)
