"""Lightweight formal-verification backend (v1.0.0, optional zero-hard-dependency).

Wraps the tools already present on many FPGA/verification boxes -- **Yosys** (its
built-in ``sat`` command) and an **SMT solver** (Z3 / Bitwuzla / Boolector via the
SMT2 flow) -- to feed the SVA + ``bind`` assertions that ``emit_testbench`` already
generates into BMC (bounded model check) and k-induction.

Design principles (mirroring the project's "zero hard dependency" rule):
  * importing this module never requires Yosys/Z3; they are probed at run time;
  * when the toolchain is absent the tool returns a **loud, actionable error**
    (never a silent pass), consistent with the anti-silent-pass stance;
  * a counterexample is reported as a real failure with the failing step / signal
    values, not swallowed.

Two proof modes:
  * ``bmc``      -- bounded model check up to ``-maxsteps N``: finds shallow bugs
                    (the deep protocol deadlocks / CDC bugs simulation rarely hits).
  * ``induction`` -- k-induction (``-tempinduct``): proves a property holds for ALL
                    time, not just within a bound.

Example:
    python3 -m fpga_toolbox.formal_backend --rtl dut.sv --mode bmc --maxsteps 20
"""

from __future__ import annotations

import json
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


# ---------------------------------------------------------------------------
# Toolchain probing
# ---------------------------------------------------------------------------

def probe_formal_env() -> Dict[str, Any]:
    """Detect Yosys + SMT2 solver without failing silently."""
    yosys = shutil.which("yosys")
    yosys_ver: Optional[str] = None
    if yosys:
        try:
            out = subprocess.run([yosys, "-V"], capture_output=True, text=True, timeout=10, check=False)
            m = re.search(r"Yosys\s+(\S+)", out.stdout + out.stderr)
            yosys_ver = m.group(1) if m else "unknown"
        except Exception:
            yosys_ver = None
    solver = next((s for s in ("z3", "bitwuzla", "boolector", "yices", "cvc4", "cvc5")
                   if shutil.which(s)), None)
    return {
        "yosys": {"path": yosys, "version": yosys_ver, "available": bool(yosys)},
        "smt_solver": {"name": solver, "path": shutil.which(solver) if solver else None,
                       "available": bool(solver)},
        "sby": {"available": bool(shutil.which("sby"))},
    }


def _read_assertions(rtl_text: str) -> List[str]:
    """Extract ``assert(...)`` / ``assert property (...)`` statements for reporting.

    Uses a word boundary so a signal *named* assert (e.g. ``output logic assert_en``)
    or a port declaration containing the substring does not falsely count as an
    assertion -- only an actual ``assert`` statement (immediate or concurrent).
    """
    pats = re.findall(r"\bassert\b\s*(?:property\b\s*)?\(([^;]+?)\)", rtl_text, flags=re.DOTALL)
    return [re.sub(r"\s+", " ", p).strip() for p in pats if p.strip()]


# ---------------------------------------------------------------------------
# Proof flow (Yosys read → prep → sat)
# ---------------------------------------------------------------------------

def _run_yosys_sat(
    rtl_file: Path,
    mode: str,
    maxsteps: int,
    top: Optional[str],
    timeout_sec: int,
    cex_vcd: Optional[str] = None,
) -> Dict[str, Any]:
    """Build and run a Yosys script; parse the SAT/SMT verdict."""
    yosys = shutil.which("yosys")
    assert yosys  # caller checks
    # -seq N   => bounded model check to depth N (finds shallow bugs).
    # -tempinduct => k-induction (proves the property holds for ALL time).
    # -prove-asserts turns every $assert into a proof obligation.
    # async2sync is REQUIRED: yosys `sat` cannot import $adff (async-reset FF)
    # cells, so an async-reset design would otherwise error out.
    sat_args = ["-seq", str(maxsteps)] if mode == "bmc" else ["-tempinduct", "-maxsteps", str(maxsteps)]
    # -dump_vcd <file> makes yosys write the counterexample as a VCD, closing the
    # roadmap Phase 2 link "形式化反例可直接转成复现波形". Only meaningful when a
    # proof can fail (BMC / induction base case).
    vcd_line = ""
    if cex_vcd:
        vcd_path = Path(cex_vcd)
        vcd_path.parent.mkdir(parents=True, exist_ok=True)
        vcd_line = f" -dump_vcd {vcd_path.resolve()}"
    rtl_arg = str(rtl_file.resolve())
    script = (
        f"read_verilog -formal -sv {rtl_arg}\n"
        + (f"hierarchy -top {top}\n" if top else "hierarchy -auto-top\n")
        + "prep\n"
        + "async2sync\n"
        + "flatten\n"
        + "sat -verify -prove-asserts " + " ".join(sat_args) + vcd_line + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="fpga_formal_") as td:
        s = Path(td) / "proof.ys"
        s.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [yosys, "-s", str(s)],
                capture_output=True, text=True, timeout=timeout_sec, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "log": f"yosys exceeded {timeout_sec}s"}
        # Symlink/copy the RTL into the temp cwd is unnecessary; use absolute path.
        if not proc.stdout and not proc.stderr:
            return {"status": "ERROR", "log": "yosys produced no output"}
        return {"status": "OK", "stdout": proc.stdout, "stderr": proc.stderr,
                "returncode": proc.returncode, "log": proc.stdout + "\n" + proc.stderr}


def _parse_verdict(res: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Interpret a yosys ``sat -verify -prove-asserts`` run.

    The decisive signal is a single line in the log:
      * ``ERROR: Called with -verify and proof did fail!``  -> a counterexample was
        found within the bound (BMC) or the induction base case (property FAILS);
      * no such error and the script ran to completion -> the property HOLDS
        (BMC: no violation within ``maxsteps``; induction: proved for all time).

    We do NOT rely on a value table or exit code (both are ambiguous across yosys
    versions); the "proof did fail" line is emitted exactly when an assertion is
    violated, which is what the anti-silent-pass contract needs.
    """
    combined = res.get("stdout", "") + "\n" + res.get("stderr", "")
    if res.get("status") == "TIMEOUT":
        return {"verdict": "TIMEOUT", "cex": None}

    if re.search(r"proof did fail|SAT proof finished - FAIL|Counterexample", combined, re.I):
        return {"verdict": "FAILED", "cex": _extract_cex(combined)}
    if re.search(r"Called with -verify", combined):
        # -verify present but a different -verify error -> treat as inconclusive.
        return {"verdict": "INCONCLUSIVE", "cex": None,
                "note": "yosys -verify reported an unexpected condition; inspect the log.",
                "log_tail": combined[-1500:]}
    if "SAT solving finished" in combined or "Temporal induction" in combined or "End of script" in combined:
        return {"verdict": "PROVED", "cex": None}
    return {"verdict": "INCONCLUSIVE", "cex": None,
            "note": "yosys produced no recognizable proof verdict; inspect the log.",
            "log_tail": combined[-1500:]}


def _extract_cex(combined: str) -> str:
    """Pull the value-table rows belonging to the counterexample."""
    lines = combined.splitlines()
    out: List[str] = []
    capture = False
    for ln in lines:
        if "Signal Name" in ln or set(ln.strip()) <= {"-", " "}:
            capture = True
            continue
        if capture:
            if ln.strip().startswith("End of script") or not ln.strip():
                break
            out.append(ln.rstrip())
    return "\n".join(out)[:2000] or "(counterexample produced; see yosys_log_tail)"


# ---------------------------------------------------------------------------
# Tool entry
# ---------------------------------------------------------------------------

def tool_formal_verify(
    rtl_file: str,
    mode: str = "bmc",
    maxsteps: int = 20,
    top: Optional[str] = None,
    timeout_sec: int = 300,
    out_json: Optional[str] = None,
    out_vcd: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a lightweight formal proof (BMC or k-induction) over ``rtl_file``'s
    embedded SVA/assert/assume properties via Yosys ``sat``."""
    if mode not in ("bmc", "induction"):
        return err_result("formal_verify", f"mode must be 'bmc' or 'induction', got {mode!r}")
    try:
        maxsteps = int(maxsteps)
        timeout_sec = int(timeout_sec)
    except (TypeError, ValueError):
        return err_result("formal_verify", f"maxsteps/timeout_sec must be integers, got {maxsteps!r}/{timeout_sec!r}")

    env = probe_formal_env()
    if not env["yosys"]["available"]:
        return err_result(
            "formal_verify",
            "Yosys not found on PATH -- required for the formal backend.",
            diagnostics=[{"severity": "ERROR", "code": "E050", "path": "formal_env.yosys",
                          "message": "Install Yosys (with the `sat` command) to run formal proofs."}],
        )
    if not env["smt_solver"]["available"]:
        # yosys sat uses its own built-in SAT solver; SMT is only needed for the
        # SMT2 flow, so this is a warning, not a hard error.
        env["smt_solver"]["note"] = "No SMT2 solver found; using yosys built-in SAT solver."

    p = Path(rtl_file)
    if not p.is_file():
        return err_result("formal_verify", f"RTL file not found: {rtl_file}")

    rtl_text = p.read_text(encoding="utf-8", errors="replace")
    assertions = _read_assertions(rtl_text)
    if not assertions:
        # Nothing to prove -> fail loud (anti-silent-pass): a formal run with zero
        # assertions proves nothing and must not be reported as a pass.
        return err_result(
            "formal_verify",
            "No assert/assert-property found in the RTL -- formal proof has nothing to verify.",
            data={"rtl_file": str(p.resolve()), "assertions_found": 0},
            diagnostics=[{"severity": "ERROR", "code": "E051", "path": p.name,
                          "message": "Add assert()/assert property() (or use emit_testbench's SVA+bind) "
                                     "before running formal verification."}],
        )

    res = _run_yosys_sat(p, mode, maxsteps, top, timeout_sec, cex_vcd=out_vcd)
    verdict = _parse_verdict(res, mode)

    data: Dict[str, Any] = {
        "rtl_file": str(p.resolve()),
        "mode": mode,
        "maxsteps": maxsteps,
        "top": top,
        "assertions_checked": assertions,
        "assertion_count": len(assertions),
        "formal_env": env,
        "verdict": verdict["verdict"],
        "counterexample": verdict.get("cex"),
        "note": verdict.get("note"),
        "yosys_log_tail": (res.get("log") or "")[-3000:],
    }
    # A counterexample VCD is the reproduction waveform -- feed it straight into
    # diagnose_waveform to see the failing timing (roadmap: 反例 -> 复现波形).
    if out_vcd and Path(out_vcd).is_file():
        data["out_vcd"] = str(Path(out_vcd).resolve())
        data["note"] = (verdict.get("note") or "") + \
            " Counterexample dumped to VCD; feed into diagnose_waveform to view failing timing."
    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_json"] = str(op.resolve())

    if verdict["verdict"] == "PROVED":
        return ok_result("formal_verify", data)
    if verdict["verdict"] == "FAILED":
        return err_result("formal_verify",
                          f"Formal proof FAILED: a counterexample was found ({mode}, maxsteps={maxsteps}).",
                          data=data,
                          diagnostics=[{"severity": "ERROR", "code": "E052", "path": p.name,
                                        "message": "Counterexample: see data.counterexample."}])
    # TIMEOUT / INCONCLUSIVE -- fail loud, never claim proved.
    return err_result("formal_verify",
                      f"Formal proof {verdict['verdict']} (not proved) -- see data.note / yosys_log_tail.",
                      data=data,
                      diagnostics=[{"severity": "WARNING", "code": "E053", "path": p.name,
                                    "message": verdict.get("note", f"proof {verdict['verdict']}")}])