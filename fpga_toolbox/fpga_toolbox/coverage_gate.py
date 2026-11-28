"""Tool 15: Verilator code-coverage parsing + minimum-coverage gate (v0.9.0).

Closes the "no native coverage loop" gap called out in the roadmap. Verilator, run
with ``--coverage`` (or ``--coverage-line --coverage-toggle``), emits:

  * ``coverage.dat``     -- per-instance structured records (one line, key=value pairs)
  * ``coverage.txt``     -- the human-readable annotated summary ``info/cov`` prints
  * per-source ``*.cov`` -- ``!0:Line`` / ``Toggle`` / ``Branch`` comment blocks

This module parses any of them into a uniform structure and applies a configurable
minimum-coverage gate (line / toggle / branch / FSM), failing loudly -- never
silently passing -- when a metric is below threshold or unparsable.

Zero hard dependency: importing never requires Verilator; it only parses coverage
artifacts the caller already produced.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


# ---------------------------------------------------------------------------
# Parsers for the three Verilator coverage artifact shapes
# ---------------------------------------------------------------------------

def _parse_coverage_dat(text: str) -> Dict[str, Any]:
    """Parse ``coverage.dat``: one record per line of ``key=value`` pairs.

    Each record carries ``page`` (Line/Toggle/Branch/...), ``point``, ``hits``,
    and an optional ``per_instance`` flag. We aggregate counts by page type.
    """
    by_type: Dict[str, Dict[str, int]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        kv: Dict[str, str] = {}
        for tok in line.split():
            if "=" in tok:
                k, _, v = tok.partition("=")
                kv[k] = v
        page = kv.get("page", "")
        if not page:
            continue
        bucket = by_type.setdefault(page.lower(), {"total": 0, "covered": 0})
        bucket["total"] += 1
        hits = _to_int(kv.get("hits", "0"))
        if hits > 0:
            bucket["covered"] += 1
    return by_type


def _parse_coverage_txt(text: str) -> Dict[str, Any]:
    """Parse the ``info/cov`` textual summary.

    Looks for the trailing ``Coverage Summary`` block with per-metric
    ``<Metric> Coverage: NN.NNN %`` lines, plus ``Lines: x of y`` style counts.
    """
    by_type: Dict[str, Dict[str, Any]] = {}
    pct_re = re.compile(r"(Line|Toggle|Branch|FSM)\s+Coverage:\s*([\d.]+)\s*%", re.IGNORECASE)
    for m in pct_re.finditer(text):
        name = m.group(1).lower()
        by_type.setdefault(name, {})["percent"] = float(m.group(2))
    # "Lines: 12 of 20 covered" style
    cnt_re = re.compile(r"(Line|Toggle|Branch|FSM)s?:\s*(\d+)\s+of\s+(\d+)", re.IGNORECASE)
    for m in cnt_re.finditer(text):
        name = m.group(1).lower()
        b = by_type.setdefault(name, {})
        b["covered"] = int(m.group(2))
        b["total"] = int(m.group(3))
    return by_type


def _parse_source_cov(text: str) -> Dict[str, Any]:
    """Parse a per-source ``*.cov`` file (annotated source with ``!0:Line`` markers).

    Verilator writes blocks like::

        100 :Line   !0:Line
        120         Toggle
        5           Branch

    where a ``!0`` marker means an *uncovered* point. We count each marker type.
    """
    by_type: Dict[str, Dict[str, int]] = {}
    for line in text.splitlines():
        for m in re.finditer(r"(?:(\d+)|!(\d+)):(\w+)", line):
            covered_num, uncovered_num, kind = m.group(1), m.group(2), m.group(3)
            bucket = by_type.setdefault(kind.lower(), {"total": 0, "covered": 0})
            bucket["total"] += 1
            if covered_num is not None and int(covered_num) > 0:
                bucket["covered"] += 1
    return by_type


def _to_int(v: Any, default: int = 0) -> int:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Uncovered-line extraction (feeds coverage-directed mutation targeting)
# ---------------------------------------------------------------------------

def extract_uncovered_lines(coverage_path: str) -> Dict[str, Any]:
    """Extract the set of uncovered *source line numbers* from Verilator annotated
    ``*.cov`` files.

    Verilator's per-source ``*.cov`` reproduces the source with a coverage column:
    a point on source line N is emitted as ``<hits> :Line`` (covered, hits>0) or
    ``!0 :Line`` (uncovered). We walk the annotated file, tracking the embedded
    source line numbers, and return every line carrying an uncovered Line/Branch
    point. This is what lets ``suggest_mutations`` *target* mutations at the exact
    regions the tests never exercised -- closing the coverage->mutation loop.

    Returns ``{"uncovered": sorted set[int], "total_points": int, "uncovered_points": int}``.
    """
    p = Path(coverage_path)
    covs = sorted(p.glob("*.cov")) if p.is_dir() else ([p] if p.suffix == ".cov" else [])
    uncovered: set = set()
    total_points = 0
    uncovered_points = 0
    # Verilator's annotated ``*.cov`` interleaves two distinct line kinds:
    #   * a BARE number on its own line  -> the *source* line number (a marker);
    #   * `<hits> :Kind` / `!0 :Kind`    -> a coverage point attributed to the most
    #     recent source-line marker (whitespace around the colon varies by version).
    # These must NOT be conflated: `8` alone sets the source line, `1 :Line` is a
    # covered point, `!0 :Line` is an uncovered point on that same source line.
    _SRC_MARKER_RE = re.compile(r"^(\d+)\s*$")
    _POINT_RE = re.compile(r"(!\s*\d+|\d+)\s*:\s*(\w+)")
    for cf in covs:
        cur_src_line = 0
        for raw in cf.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            m_bare = _SRC_MARKER_RE.match(line)
            if m_bare:
                cur_src_line = int(m_bare.group(1))
                continue
            for m in _POINT_RE.finditer(line):
                hits_tok, kind = m.group(1), m.group(2).lower()
                total_points += 1
                if hits_tok.startswith("!"):
                    uncovered_points += 1
                    if kind in ("line", "branch") and cur_src_line:
                        uncovered.add(cur_src_line)
                # covered points don't contribute to `uncovered`
    return {
        "uncovered": sorted(uncovered),
        "total_points": total_points,
        "uncovered_points": uncovered_points,
    }


# ---------------------------------------------------------------------------
# Metric aggregation + gating
# ---------------------------------------------------------------------------

def _pct(covered: int, total: int) -> Optional[float]:
    if total <= 0:
        return None
    return round(covered / total * 100.0, 3)


def _finalize(by_type: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Ensure each metric bucket has a resolved percent."""
    out: Dict[str, Dict[str, Any]] = {}
    for name, b in by_type.items():
        covered = b.get("covered", 0)
        total = b.get("total", 0)
        pct = b.get("percent")
        if pct is None:
            pct = _pct(covered, total)
        out[name] = {"covered": covered, "total": total, "percent": pct}
    return out


DEFAULT_THRESHOLDS: Dict[str, float] = {"line": 90.0, "toggle": 80.0, "branch": 80.0}


def apply_gate(
    metrics: Dict[str, Dict[str, Any]],
    thresholds: Dict[str, float],
) -> Tuple[bool, List[Dict[str, Any]], Dict[str, Any]]:
    """Apply per-metric minimum-coverage thresholds. Returns (passed, failures, summary)."""
    failures: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for name, thr in thresholds.items():
        m = metrics.get(name)
        if m is None or m.get("percent") is None:
            # Metric requested but not present: fail loudly (never silently pass).
            summary[name] = {"percent": None, "threshold": thr, "status": "MISSING"}
            failures.append({
                "severity": "ERROR",
                "code": "E040",
                "path": f"coverage.{name}",
                "message": f"Coverage metric '{name}' not found in the report (cannot verify >= {thr}%).",
            })
            continue
        pct = float(m["percent"])
        status = "PASS" if pct >= thr else "FAIL"
        summary[name] = {"percent": pct, "threshold": thr, "status": status,
                         "covered": m.get("covered"), "total": m.get("total")}
        if status == "FAIL":
            failures.append({
                "severity": "ERROR",
                "code": "E041",
                "path": f"coverage.{name}",
                "message": f"{name} coverage {pct}% is below threshold {thr}%.",
            })
    return (not failures), failures, summary


# ---------------------------------------------------------------------------
# Artifact discovery
# ---------------------------------------------------------------------------

def _auto_discover(coverage_path: Path) -> Optional[Tuple[str, str]]:
    """Return (parser_name, text) for a coverage artifact, or None."""
    for name in ("coverage.dat", "coverage.txt"):
        p = coverage_path / name
        if p.is_file():
            return (name, p.read_text(encoding="utf-8", errors="replace"))
    # any *.cov (annotated source) -- concatenate
    covs = sorted(coverage_path.glob("*.cov"))
    if covs:
        return ("source_cov", "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in covs))
    return None


# ---------------------------------------------------------------------------
# Tool entry point
# ---------------------------------------------------------------------------

def tool_coverage_gate(
    coverage_path: str,
    min_line: float = DEFAULT_THRESHOLDS["line"],
    min_toggle: float = DEFAULT_THRESHOLDS["toggle"],
    min_branch: float = DEFAULT_THRESHOLDS["branch"],
    min_fsm: Optional[float] = None,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse Verilator coverage artifacts and enforce minimum-coverage gates."""
    for name, val in (("min_line", min_line), ("min_toggle", min_toggle), ("min_branch", min_branch), ("min_fsm", min_fsm)):
        if val is None:
            continue
        try:
            float(val)
        except (TypeError, ValueError):
            return err_result("coverage_gate", f"{name} must be a number, got {val!r}")

    p = Path(coverage_path)
    if p.is_file():
        text = p.read_text(encoding="utf-8", errors="replace")
        lower = p.name.lower()
        if p.suffix == ".dat":
            by_type = _parse_coverage_dat(text)
        elif p.suffix == ".txt":
            by_type = _parse_coverage_txt(text)
        elif p.suffix == ".cov":
            by_type = _parse_source_cov(text)
        else:
            by_type = _parse_coverage_dat(text) or _parse_coverage_txt(text)
        base = p
    elif p.is_dir():
        discovered = _auto_discover(p)
        if discovered is None:
            return err_result(
                "coverage_gate",
                f"No coverage artifacts (coverage.dat / coverage.txt / *.cov) found in: {coverage_path}",
                diagnostics=[{"severity": "ERROR", "code": "E040", "path": coverage_path,
                              "message": "Run Verilator with --coverage to produce coverage.dat."}],
            )
        pname, text = discovered
        by_type = {"coverage.dat": _parse_coverage_dat, "coverage.txt": _parse_coverage_txt,
                   "source_cov": _parse_source_cov}[pname](text)
        base = p
    else:
        return err_result("coverage_gate", f"Coverage path not found: {coverage_path}")

    metrics = _finalize(by_type)
    thresholds: Dict[str, float] = {"line": float(min_line), "toggle": float(min_toggle), "branch": float(min_branch)}
    if min_fsm is not None:
        thresholds["fsm"] = float(min_fsm)

    passed, failures, summary = apply_gate(metrics, thresholds)

    data: Dict[str, Any] = {
        "coverage_path": str(p.resolve()),
        "metrics": metrics,
        "thresholds": thresholds,
        "summary": summary,
        "passed": passed,
        "failure_count": len(failures),
    }

    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(__import__("json").dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_json"] = str(op.resolve())

    if not passed:
        return err_result(
            "coverage_gate",
            f"Coverage gate failed: {len(failures)} metric(s) below threshold or missing.",
            data=data,
            diagnostics=failures,
        )
    return ok_result("coverage_gate", data)


if __name__ == "__main__":
    import sys

    from .cli import run_single_tool

    sys.exit(run_single_tool("coverage_gate"))
