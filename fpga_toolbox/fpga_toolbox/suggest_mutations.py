"""Tool 14: Auto-generate mutation specs from RTL structure (v0.9.0 suggest_mutations).

Solves the "hand-writing mutations.yaml is expensive and misses key logic" problem
called out in the roadmap. Instead of an author manually listing file/old/new
triples, this tool *derives* high-value mutation candidates directly from the RTL:

  * comparison operators  (== -> !=, < -> <=, > -> <, ...)      -- boundary bugs
  * arithmetic operators  (+ -> -, * -> +, & -> |, ...)         -- datapath bugs
  * reset polarity / sync-async flips
  * FSM next-state assignments (state -> a different enumeration literal)
  * handshake/valid-ready gating conditions
  * if/else branch condition inversion

Each candidate is emitted in the *exact* schema ``mutation_runner.load_mutations``
consumes, so the output can be piped straight into ``run_mutation``:

    python3 -m fpga_toolbox suggest_mutations --rtl-file dut.sv --out mutations.yaml
    python3 -m fpga_toolbox run_mutation --workdir . --mutation-spec mutations.yaml --test-cmd ./sim.sh

Ranking by category keeps the cheapest-to-kill, highest-signal mutations first.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


# ---------------------------------------------------------------------------
# Mutation operator tables
# ---------------------------------------------------------------------------

# Comparison operators: (old, new, category, why). These are the highest-signal
# mutations -- off-by-one / boundary bugs hide behind every < vs <= and == vs !=.
_COMPARISON_OPS: List[Tuple[str, str, str, str]] = [
    ("==", "!=", "comparison", "equality flipped"),
    ("!=", "==", "comparison", "inequality flipped"),
    ("<=", "<", "comparison", "drop boundary equality"),
    ("<", "<=", "comparison", "add boundary equality"),
    (">=", ">", "comparison", "drop boundary equality"),
    (">", ">=", "comparison", "add boundary equality"),
]

_ARITH_OPS: List[Tuple[str, str, str, str]] = [
    ("+", "-", "arithmetic", "add->sub"),
    ("-", "+", "arithmetic", "sub->add"),
    ("*", "+", "arithmetic", "mul->add"),
    ("&", "|", "bitwise", "and->or"),
    ("|", "&", "bitwise", "or->and"),
    ("^", "&", "bitwise", "xor->and"),
    ("<<", ">>", "shift", "shift direction"),
    (">>", "<<", "shift", "shift direction"),
]

# Reset polarity flips: active-low <-> active-high.
_RESET_FLIPS: List[Tuple[str, str, str, str]] = [
    ("negedge", "posedge", "reset", "async edge polarity"),
    ("posedge", "negedge", "reset", "sync edge polarity"),
]

# Handshake / reset signal polarity: common active-low signals whose sense,
# if inverted, produces the classic "never comes out of reset" bug.
_RESET_POLARITY: List[Tuple[str, str, str, str]] = [
    ("!rst_n", "rst_n", "reset_polarity", "active-low sense dropped"),
    ("!aresetn", "aresetn", "reset_polarity", "active-low sense dropped"),
    ("!reset_n", "reset_n", "reset_polarity", "active-low sense dropped"),
]

# Identifiers that look like FSM state registers (used to target next-state logic).
_FSM_NAME_HINTS = ("state", "fsm", "cs", "ns", "curr", "next", "st_")


# ---------------------------------------------------------------------------
# Source analysis helpers
# ---------------------------------------------------------------------------

def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _line_of(src: str, index: int) -> int:
    return src[:index].count("\n") + 1


def _looks_like_fsm_signal(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in _FSM_NAME_HINTS)


def _find_enumerated_states(src: str) -> List[str]:
    """Extract enumeration literal names from typedef-enum / localparam declarations."""
    states: List[str] = []
    # typedef enum [logic [N:0]] { A, B, C } state_t;
    # The optional packed dimension `[N:0]` sits between `enum` and `{`, so allow
    # any non-`{`/`;` chars (logic, bit widths, etc.) in between.
    for m in re.finditer(r"\benum\b[^{;]*\{([^}]*)\}", src):
        for lit in m.group(1).split(","):
            lit = lit.split("=")[0].strip()
            if re.match(r"^[A-Za-z_]\w*$", lit):
                states.append(lit)
    # localparam [1:0] IDLE=0, RUN=1, ... ;
    for m in re.finditer(r"localparam\b[^;]*?=\s*([A-Za-z_]\w*)", src):
        if m.group(1) not in states:
            states.append(m.group(1))
    return states


def _is_inside_string(src: str, index: int) -> bool:
    """Cheap check: is this offset inside a quoted string?"""
    return src.rfind('"', 0, index) > src.rfind("\n", 0, index)


def _is_assignment_context(src: str, index: int, op: str) -> bool:
    """Reserved: distinguish nonblocking assignment `x <= val;` from a comparison.

    Kept as a hook, but the real fix for broken `x <== y;` mutants is
    ``_find_operator_positions`` below, which refuses to match a single-char
    operator (`<`, `>`) inside a two-char one (`<=`, `>=`). Mutating the leading
    `<` of `<=` to `<=` is what produced the invalid `<==`; the assignment-vs-
    comparison distinction is a secondary quality concern handled there too.
    """
    return False


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def _iter_operator_candidates(
    src: str,
    table: List[Tuple[str, str, str, str]],
    max_per_op: int,
    seen_lines: Dict[str, set],
) -> List[Dict[str, Any]]:
    """Yield one mutation per operator occurrence, skipping comments/strings.

    Respects operator *boundaries*: a single-char operator (`<`, `>`, `=`, `+`)
    must not be matched inside a two-char operator (`<=`, `>=`, `==`, `!=`, `<<`).
    That overlap is what produced the invalid `x <== y;` mutants — mutating the
    leading `<` of `<=` to `<=` is a syntax error, not a useful boundary bug.
    Multi-char operators are matched first and the spans they occupy are masked
    from single-char scans.
    """
    out: List[Dict[str, Any]] = []
    # All operators in this table, longest first.
    ops = sorted({e[0] for e in table}, key=len, reverse=True)
    # Spans already claimed by a longer operator -> mask from shorter needles.
    claimed: List[Tuple[int, int]] = []

    def _find_all(needle: str) -> List[int]:
        res, start = [], 0
        while True:
            i = src.find(needle, start)
            if i < 0:
                return res
            res.append(i)
            start = i + len(needle)

    def _overlaps_claimed(i: int, length: int) -> bool:
        return any(not (i + length <= s or i >= e) for s, e in claimed)

    for needle in ops:
        entry = next((e for e in table if e[0] == needle), None)
        if entry is None:
            continue
        _, new, cat, why = entry
        for i in _find_all(needle):
            if _is_inside_string(src, i):
                continue
            if _overlaps_claimed(i, len(needle)):
                continue
            claimed.append((i, i + len(needle)))
            line = _line_of(src, i)
            key = f"{line}:{needle}"
            if key in seen_lines.get(cat, set()):
                continue
            seen_lines.setdefault(cat, set()).add(key)
            window = src[max(0, i - 24): i + len(needle) + 24].strip()
            out.append({
                "file": "",  # filled by caller (relative path)
                "old": window,
                "new": _swap_in_window(window, needle, new),
                "category": cat,
                "line": line,
                "why": why,
            })
    return out


def _swap_in_window(window: str, old: str, new: str) -> str:
    """Replace the first occurrence of `old` with `new` inside a context window."""
    idx = window.find(old)
    if idx < 0:
        return window
    return window[:idx] + new + window[idx + len(old):]


def _comparison_candidates(src: str, rel: str, max_per_op: int) -> List[Dict[str, Any]]:
    cands = _iter_operator_candidates(src, _COMPARISON_OPS, max_per_op, {})
    for c in cands:
        c["file"] = rel
    return cands


def _arith_candidates(src: str, rel: str, max_per_op: int) -> List[Dict[str, Any]]:
    cands = _iter_operator_candidates(src, _ARITH_OPS, max_per_op, {})
    for c in cands:
        c["file"] = rel
    return cands


def _reset_candidates(src: str, rel: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for old, new, cat, why in _RESET_FLIPS + _RESET_POLARITY:
        for m in re.finditer(re.escape(old), src):
            i = m.start()
            if _is_inside_string(src, i):
                continue
            window = src[max(0, i - 24): i + len(old) + 24].strip()
            out.append({
                "file": rel,
                "old": window,
                "new": _swap_in_window(window, old, new),
                "category": cat,
                "line": _line_of(src, i),
                "why": why,
            })
    return out


def _fsm_candidates(src: str, rel: str, states: List[str]) -> List[Dict[str, Any]]:
    """Mutate FSM next-state / case branches toward a different enumerated state."""
    out: List[Dict[str, Any]] = []
    if len(states) < 2:
        return out
    # Find a state register name.
    state_regs = [s for s in re.findall(r"\b([A-Za-z_]\w*)\b", src) if _looks_like_fsm_signal(s)]
    # Target case-item comparisons and next-state assignments: `STATE_X :` or
    # `reg <= STATE_X;` -- flip the literal to a *different* state.
    for lit in states:
        for m in re.finditer(rf"\b{re.escape(lit)}\b", src):
            i = m.start()
            if _is_inside_string(src, i):
                continue
            others = [s for s in states if s != lit]
            new_lit = others[hash((lit, i)) % len(others)]
            window = src[max(0, i - 16): i + len(lit) + 16].strip()
            out.append({
                "file": rel,
                "old": window,
                "new": _swap_in_window(window, lit, new_lit),
                "category": "fsm",
                "line": _line_of(src, i),
                "why": f"state {lit} -> {new_lit}",
            })
    return out


def _branch_candidates(src: str, rel: str) -> List[Dict[str, Any]]:
    """Invert if() branch conditions -- covers untaken control paths."""
    out: List[Dict[str, Any]] = []
    for m in re.finditer(r"\bif\s*\(([^()]{1,80})\)", src):
        i = m.start(1)
        cond = m.group(1).strip()
        if not cond or _is_inside_string(src, i):
            continue
        window = src[max(0, i - 4): i + len(cond) + 1].strip()
        out.append({
            "file": rel,
            "old": window,
            "new": _swap_in_window(window, cond, f"!({cond})"),
            "category": "branch",
            "line": _line_of(src, i),
            "why": "if-condition inverted",
        })
    return out


def _dedupe(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for c in cands:
        key = (c["file"], c["old"], c["new"])
        if key in seen or c["old"] == c["new"]:
            continue
        seen.add(key)
        out.append(c)
    return out


def suggest_mutations_for_source(src: str, rel: str, max_per_op: int = 6) -> List[Dict[str, Any]]:
    """Return ranked, de-duplicated mutation candidates for one RTL source string."""
    code = _strip_comments(src)
    states = _find_enumerated_states(code)
    cands: List[Dict[str, Any]] = []
    cands += _reset_candidates(code, rel)
    cands += _comparison_candidates(code, rel, max_per_op)
    cands += _fsm_candidates(code, rel, states)
    cands += _arith_candidates(code, rel, max_per_op)
    cands += _branch_candidates(code, rel)
    cands = _dedupe(cands)
    # Tag each with its relative file for the runner.
    for c in cands:
        c["file"] = rel
    return cands


def _format_yaml(mutations: List[Dict[str, Any]]) -> str:
    """Emit mutations in the runner's JSON/YAML contract (list under 'mutations')."""
    lines = ["mutations:"]
    for idx, m in enumerate(mutations, 1):
        mid = f"M{idx:02d}"
        lines.append(f"  - id: {mid}")
        lines.append(f"    file: {m['file']}")
        lines.append(f"    old: {yaml_quote(m['old'])}")
        lines.append(f"    new: {yaml_quote(m['new'])}")
        desc = f"[{m['category']}] L{m['line']} {m['why']}"
        lines.append(f"    desc: {yaml_quote(desc)}")
    return "\n".join(lines) + "\n"


def yaml_quote(s: str) -> str:
    s = s.replace("\n", " ").replace('"', '\\"')
    return f'"{s}"'


def tool_suggest_mutations(
    rtl_file: str,
    out_spec: Optional[str] = None,
    categories: Optional[List[str]] = None,
    max_per_op: int = 6,
    max_total: int = 200,
    coverage_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Auto-generate a mutation spec from an RTL file's structure.

    With ``coverage_dir`` pointing at Verilator annotated ``*.cov`` output, the
    candidates are *coverage-directed*: those landing on uncovered source lines are
    ranked first and flagged, closing the loop between ``coverage_gate`` (which
    reports the uncovered regions) and ``run_mutation`` (which verifies the tests
    actually kill mutants there). This is the v0.9.0 "低覆盖区域 → 定向变异" link.
    """
    try:
        max_per_op = int(max_per_op)
        max_total = int(max_total)
    except (TypeError, ValueError):
        return err_result("suggest_mutations", f"max_per_op/max_total must be integers, got {max_per_op!r}/{max_total!r}")

    p = Path(rtl_file)
    if not p.is_file():
        return err_result("suggest_mutations", f"RTL file not found: {rtl_file}")

    src = p.read_text(encoding="utf-8", errors="replace")
    all_cands = suggest_mutations_for_source(src, p.name, max_per_op=max_per_op)

    if categories:
        want = {c.lower() for c in categories}
        all_cands = [c for c in all_cands if c["category"] in want]

    # --- coverage-directed targeting (optional) ---
    coverage_targeting: Dict[str, Any] = {"enabled": False}
    if coverage_dir:
        try:
            from .coverage_gate import extract_uncovered_lines

            cov = extract_uncovered_lines(coverage_dir)
            uncovered = set(cov.get("uncovered", []))
            targeted = 0
            for c in all_cands:
                c["uncovered_line"] = c.get("line") in uncovered
                if c["uncovered_line"]:
                    targeted += 1
            # Rank uncovered-region candidates first, then by line.
            all_cands.sort(key=lambda c: (not c["uncovered_line"], c.get("line", 0)))
            coverage_targeting = {
                "enabled": True,
                "coverage_dir": str(Path(coverage_dir).resolve()),
                "uncovered_lines": cov.get("uncovered", []),
                "uncovered_point_count": cov.get("uncovered_points", 0),
                "targeted_mutations": targeted,
                "note": (
                    "Candidates on uncovered source lines are ranked first "
                    "(coverage-directed mutation). Feed the ranked spec to run_mutation."
                ),
            }
        except Exception as exc:
            return err_result("suggest_mutations", f"coverage targeting failed: {exc}")

    all_cands = all_cands[:max_total]

    # Summary by category so the caller sees the mutation surface at a glance.
    by_cat: Dict[str, int] = {}
    for c in all_cands:
        by_cat[c["category"]] = by_cat.get(c["category"], 0) + 1

    data: Dict[str, Any] = {
        "rtl_file": str(p.resolve()),
        "total_suggested": len(all_cands),
        "by_category": by_cat,
        "coverage_targeting": coverage_targeting,
        "mutations": all_cands,
    }

    if out_spec:
        op = Path(out_spec)
        try:
            op.parent.mkdir(parents=True, exist_ok=True)
            text = _format_yaml(all_cands)
            op.write_text(text, encoding="utf-8")
            data["out_spec"] = str(op.resolve())
            data["format"] = "yaml" if op.suffix.lower() in (".yaml", ".yml") else "json"
            data["note"] = (
                "Pipe straight into run_mutation: "
                f"python3 -m fpga_toolbox run_mutation --workdir <dir> --mutation-spec {op} --test-cmd ./sim.sh"
            )
        except Exception as exc:
            return err_result("suggest_mutations", f"Failed to write out_spec: {exc}", data=data)

    return ok_result("suggest_mutations", data)


if __name__ == "__main__":
    import sys

    from .cli import run_single_tool

    sys.exit(run_single_tool("suggest_mutations"))
