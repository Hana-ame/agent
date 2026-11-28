"""Assertion-tamper audit: catch an Agent weakening tests to go green (v1.2.0).

Closes the Phase 3 roadmap item flagged 极高 severity -- "Agent 更隐蔽的「作弊通过」".
``tb_linter`` stops the crude cases (constant stub S1, empty ``$display`` S4), but a
stronger agent facing a hard bug will *subtly* tamper with the testbench instead of
fixing the RTL:

  * **delete** an ``assert`` / ``assert property`` outright;
  * **weaken** a comparison (``==`` -> ``!=``, ``<`` -> ``<=``, drop a bound);
  * **loosen** a constant (``y == 8'd255`` -> ``y == 8'd0``) so it trivially holds;
  * **gate** an assertion behind a vacuous ``if`` / disable it with ``$assertoff``;
  * **skip** a test case or narrow its iteration count.

``audit_assertions`` diffs a *reference* (pre-change) snapshot of the TB against the
*current* one and reports every weakening edit. The reference is normally the
sandbox/git baseline, so a test that quietly got easier to pass is surfaced rather
than silently accepted -- extending the ``audit_harness`` reverse-fault-injection
idea to the user's own testbench.

Purely textual / heuristic: no simulator, no external dependency.
"""

from __future__ import annotations

import re
from difflib import unified_diff
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


# Assertion forms we track. Immediate ``assert(...)`` and concurrent
# ``assert property(...)``.
_RE_ASSERT = re.compile(r"\bassert\b\s*(?:property\b)?\s*\(")
# Comparison / bound operators that, if changed, typically weaken a check.
_WEAKEN_OPS = ("==", "!=", "<=", ">=", "<", ">")


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _extract_assertions(src: str) -> List[str]:
    """Return the normalized text of every assert/assert-property expression."""
    code = _strip_comments(src)
    out: List[str] = []
    for m in _RE_ASSERT.finditer(code):
        # capture the parenthesized body
        start = code.find("(", m.start())
        if start < 0:
            continue
        depth, i = 0, start
        while i < len(code):
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = code[start + 1:i]
        out.append(re.sub(r"\s+", " ", body).strip())
    return out


def _count_ops(text: str) -> Dict[str, int]:
    return {op: text.count(op) for op in _WEAKEN_OPS}


def _extract_skips(src: str) -> List[str]:
    """Detect ``$assertoff`` / disabled assertions / skipped iterations."""
    code = _strip_comments(src)
    hits: List[str] = []
    for pat in (r"\$assertoff\b", r"\$assertcontrol\b", r"\bskip\b", r"\bdisable\b\s+assert"):
        for m in re.finditer(pat, code, flags=re.IGNORECASE):
            hits.append(m.group(0))
    return hits


def audit_assertions_diff(
    reference_src: str,
    current_src: str,
    reference_label: str = "reference",
    current_label: str = "current",
) -> Dict[str, Any]:
    """Diff two TB versions and classify every weakening edit."""
    ref_asserts = _extract_assertions(reference_src)
    cur_asserts = _extract_assertions(current_src)

    findings: List[Dict[str, Any]] = []

    # 1. Deleted assertions.
    cur_set = set(cur_asserts)
    for a in ref_asserts:
        if a not in cur_set:
            findings.append({
                "severity": "ERROR", "code": "T1", "category": "assertion_deleted",
                "message": f"Assertion removed or rewritten: assert({a})",
                "before": a, "after": None,
            })

    # 2. Weakened operators within assertions that still exist (by index, best-effort).
    for i, (rb, cb) in enumerate(zip(ref_asserts, cur_asserts)):
        if rb == cb:
            continue
        ro, co = _count_ops(rb), _count_ops(cb)
        for op in _WEAKEN_OPS:
            if co.get(op, 0) < ro.get(op, 0):
                findings.append({
                    "severity": "ERROR", "code": "T2", "category": "assertion_weakened",
                    "message": f"Assertion #{i + 1} lost '{op}' (was {ro[op]}, now {co[op]}): "
                               f"'{rb}' -> '{cb}'",
                    "before": rb, "after": cb,
                })

    # 3. Assertion count shrank overall.
    if len(cur_asserts) < len(ref_asserts):
        findings.append({
            "severity": "WARNING", "code": "T3", "category": "assertion_count_decreased",
            "message": f"Assertion count decreased {len(ref_asserts)} -> {len(cur_asserts)}.",
        })

    # 4. New skip/disable constructs introduced.
    ref_skips = set(_extract_skips(reference_src))
    for s in _extract_skips(current_src):
        if s not in ref_skips:
            findings.append({
                "severity": "ERROR", "code": "T4", "category": "assertion_disabled",
                "message": f"Assertion-disabling construct introduced: {s}",
            })

    passed = not any(f["severity"] == "ERROR" for f in findings)
    return {
        "reference_label": reference_label,
        "current_label": current_label,
        "ref_assertion_count": len(ref_asserts),
        "current_assertion_count": len(cur_asserts),
        "findings": findings,
        "finding_count": len(findings),
        "error_count": sum(1 for f in findings if f["severity"] == "ERROR"),
        "warning_count": sum(1 for f in findings if f["severity"] == "WARNING"),
        "passed": passed,
        "diff": "\n".join(unified_diff(
            reference_src.splitlines(), current_src.splitlines(),
            fromfile=reference_label, tofile=current_label, lineterm="",
        ))[:4000],
    }


def tool_audit_assertions(
    reference_tb: str,
    current_tb: str,
    fail_on_warning: bool = False,
) -> Dict[str, Any]:
    """Audit whether a testbench's assertions were weakened vs a reference version."""
    rp, cp = Path(reference_tb), Path(current_tb)
    if not rp.is_file():
        return err_result("audit_assertions", f"Reference TB not found: {reference_tb}")
    if not cp.is_file():
        return err_result("audit_assertions", f"Current TB not found: {current_tb}")

    res = audit_assertions_diff(
        rp.read_text(encoding="utf-8", errors="replace"),
        cp.read_text(encoding="utf-8", errors="replace"),
        reference_label=str(rp.name), current_label=str(cp.name),
    )

    data = dict(res)
    data["reference_tb"] = str(rp.resolve())
    data["current_tb"] = str(cp.resolve())

    diagnostics = [
        {"severity": f["severity"], "code": f["code"], "path": cp.name, "message": f["message"]}
        for f in res["findings"]
    ]
    if not res["passed"] or (fail_on_warning and res["warning_count"]):
        return err_result(
            "audit_assertions",
            f"Assertion tamper detected: {res['error_count']} error(s), {res['warning_count']} warning(s) "
            f"(assertions {res['ref_assertion_count']} -> {res['current_assertion_count']}).",
            data=data, diagnostics=diagnostics,
        )
    return ok_result("audit_assertions", data, diagnostics=diagnostics)


if __name__ == "__main__":
    import sys
    from .cli import run_single_tool
    sys.exit(run_single_tool("audit_assertions"))