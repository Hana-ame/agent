"""Tool 10: Verilator + slang simulation runner with stdbuf log retention and suite identity checks."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result
from .eda_env import probe_eda_env


# ---------------------------------------------------------------------------
# Pluggable simulation backend registry (v1.4.0)
# ---------------------------------------------------------------------------
# The roadmap v1.0.0+ item "将 sim_runner.py 抽象为统一 Backend 插件接口" -- let a
# caller pick the simulator family instead of being hard-locked to Verilator.
# A backend declares:
#   * how to detect it (binary on PATH / env override),
#   * whether it satisfies this run's requirements,
#   * how to build the command line for a given entry script.
#
# This decouples the anti-silent-pass machinery (suite identity check, auto
# diagnose, log retention -- all backend-agnostic) from the specific toolchain,
# so an Icarus / VCS / Questa / Xcelium flow reuses the same guardrails.

class SimBackend:
    def __init__(self, name: str, binary: str, *, default: bool = False,
                 min_version: Optional[Any] = None):
        self.name = name
        self.binary = binary
        self.default = default
        self.min_version = min_version

    def resolve(self) -> Optional[str]:
        """Path to the simulator binary, or None if not installed."""
        import os
        import shutil
        env = os.environ.get(self.binary.upper())
        if env and Path(env).is_file():
            return env
        return shutil.which(self.binary)

    def available(self) -> bool:
        return self.resolve() is not None

    def build_cmd(self, script: Path, suite: str, resolve_path: str, eda: Dict[str, Any]) -> List[str]:
        """Command line to run ``script`` for ``suite``. Default: bash the script."""
        import os
        cmd: List[str] = []
        if eda.get("stdbuf", {}).get("available"):
            cmd.extend(["stdbuf", "-oL", "-eL"])
        cmd.extend(["bash", str(script.name), suite])
        return cmd


# Registered backends. ``verilator`` is the default (matches current behavior);
# the others are declared so a non-Verilator flow can opt in via ``backend=``.
BACKENDS: Dict[str, SimBackend] = {
    "verilator": SimBackend("verilator", "verilator", default=True, min_version=(5, 40)),
    "icarus": SimBackend("icarus", "iverilog"),
    "vcs": SimBackend("vcs", "vcs"),
    "questa": SimBackend("questa", "vsim"),
    "xcelium": SimBackend("xcelium", "xrun"),
    "vivado": SimBackend("vivado", "xsim"),
}


def list_backends() -> List[Dict[str, Any]]:
    """Report every registered backend and whether it is installed."""
    out = []
    for name, b in BACKENDS.items():
        path = b.resolve()
        out.append({
            "name": name,
            "binary": b.binary,
            "installed": path is not None,
            "path": path,
            "is_default": b.default,
        })
    return out


def verify_suite_identities(log_text: str, expected_suites: List[str]) -> Dict[str, Any]:
    """Ported from agent/verilog/suite_verify.py: verify each named suite passed, not just PASS line count."""
    results: Dict[str, str] = {}
    current: Optional[str] = None
    # 真实 sim.sh 打印的 header 是 `== sim: <name> (top=<top>) ==`，套件名后可能
    # 带 (top=...) / (WAIT=...) 等参数。旧正则要求套件名后紧跟 `==`，对真实日志
    # 永远匹配不到 → 把所有套件误判为 missing，「逐套件身份核对」这个反静默
    # 通过护栏对真实日志从不生效（实测踩过）。
    hdr_re = re.compile(r"==\s*sim:\s*([A-Za-z0-9_-]+)")
    for line in log_text.splitlines():
        m_hdr = hdr_re.search(line)
        if m_hdr:
            current = m_hdr.group(1)
            results.setdefault(current, "STARTED")
        if current:
            if re.search(r"\bFAIL\b|\$fatal|ERROR:", line):
                results[current] = "FAIL"
            elif re.search(r"\bPASS\b", line) and results.get(current) != "FAIL":
                results[current] = "PASS"
    missing = [s for s in expected_suites if s not in results]
    failed = [s for s in expected_suites if results.get(s) != "PASS" and s not in missing]
    return {
        "expected": expected_suites,
        "observed": results,
        "missing": missing,
        "failed": failed,
        "all_verified": not missing and not failed,
    }


def _discover_waveform(script_dir: Path, log_text: str) -> Optional[Path]:
    """Locate the most recently modified waveform dump near a failed sim.

    Search order:
      1. Waveform paths referenced in the sim log (VCD/FST dump lines).
      2. ``script_dir`` (and its common output subdirs) for ``*.vcd`` / ``*.vcd.gz`` /
         ``*.fst``, newest first.

    Never raises; returns None when no dump can be found so auto-diagnose degrades
    to "no extra root cause" rather than masking the original sim failure.
    """
    candidates: List[Path] = []
    # 1) paths named in the log
    for token in re.findall(r"[\w./-]+\.(?:vcd\.gz|vcd|fst)\b", log_text, flags=re.IGNORECASE):
        tp = Path(token)
        if not tp.is_absolute():
            tp = script_dir / token
        candidates.append(tp)
    # 2) scan common output locations
    scan_dirs = [script_dir, script_dir / "sim_build", script_dir / "build", script_dir / "wave"]
    for d in scan_dirs:
        if not d.is_dir():
            continue
        for pat in ("*.vcd", "*.vcd.gz", "*.fst"):
            candidates.extend(sorted(d.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True))
    for c in candidates:
        if c.is_file() and c.stat().st_size > 0:
            return c
    return None


def _auto_diagnose_failure(
    script_dir: Path,
    log_text: str,
    protocols: Optional[List[str]],
    timeout_cycles: int,
) -> Optional[Dict[str, Any]]:
    """Run diagnose_waveform on a captured dump after a sim failure.

    Returns a compact root-cause summary dict (suitable for embedding in the
    ToolResult), or None when no waveform is available or diagnosis itself fails.
    Deliberately swallows diagnose errors: auto-diagnose is best-effort enrichment
    and must never obscure the underlying run_sim failure.
    """
    try:
        from .waveform_diag import tool_diagnose_waveform

        wf = _discover_waveform(script_dir, log_text)
        if wf is None:
            return None
        r = tool_diagnose_waveform(
            str(wf),
            protocols=protocols or ["all"],
            timeout_cycles=timeout_cycles,
            detect_first_x=True,
        )
        if not r.get("ok"):
            return {"waveform": str(wf), "diagnose_ok": False, "error": r.get("error")}
        d = r.get("data", {})
        return {
            "waveform": str(wf),
            "diagnose_ok": True,
            "reset_release_time": d.get("reset_release_time"),
            "first_x_after_reset": d.get("first_x_after_reset", [])[:5],
            "deadlocks": d.get("deadlocks", []),
            "root_cause_summary": _summarize_root_cause(d),
            "diagnostics": [
                {"severity": x.get("severity"), "code": x.get("code"), "path": x.get("path"), "message": x.get("message")}
                for x in r.get("diagnostics", [])[:10]
            ],
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"diagnose_ok": False, "error": f"auto_diagnose raised: {exc}"}


def _summarize_root_cause(d: Dict[str, Any]) -> str:
    """One-line-ish human/agent-readable root-cause summary from a diagnosis."""
    parts: List[str] = []
    deadlocks = d.get("deadlocks", [])
    if deadlocks:
        parts.append(f"{len(deadlocks)} protocol deadlock(s): " + "; ".join(x.get("detail", "") for x in deadlocks[:3]))
    xs = d.get("first_x_after_reset", [])
    if xs:
        first = xs[0]
        parts.append(f"X propagation after reset at t={first.get('time')} on {first.get('signal')}")
    if not parts:
        parts.append("No protocol deadlock or post-reset X detected in the captured waveform (failure likely logic/assertion, not a hang).")
    return " | ".join(parts)


def tool_run_sim(
    sim_script: str,
    suite: str = "all",
    expected_suites: Optional[List[str]] = None,
    timeout_sec: int = 300,
    seed: Optional[int] = None,
    wait_cycles: Optional[int] = None,
    require_slang: bool = False,
    auto_diagnose: bool = False,
    diagnose_protocols: Optional[List[str]] = None,
    diagnose_timeout_cycles: int = 100,
    backend: str = "verilator",
) -> Dict[str, Any]:
    # MCP / CLI 调用方常把数字参数序列化成字符串（JSON number → str），
    # schema 虽声明 integer，但 call_tool 不做类型强制。若直接把 str 传给
    # subprocess.run(timeout=...)，其内部 `timeout - (now - start)` 会报
    # `unsupported operand type(s) for +: 'float' and 'str'`（实测踩过）。
    # 这里在边界显式转换并给出可读错误，而不是让 TypeError 冒泡。
    try:
        timeout_sec = int(timeout_sec)
    except (TypeError, ValueError):
        return err_result("run_sim", f"timeout_sec must be an integer, got {timeout_sec!r}")
    for _name, _val in (("seed", seed), ("wait_cycles", wait_cycles)):
        if _val is not None:
            try:
                int(_val)
            except (TypeError, ValueError):
                return err_result("run_sim", f"{_name} must be an integer, got {_val!r}")
    seed = int(seed) if seed is not None else None
    wait_cycles = int(wait_cycles) if wait_cycles is not None else None

    # --- backend selection (before the script check so a bad backend is the
    # first thing a caller learns about, not masked by a missing script) ---
    be = BACKENDS.get(str(backend).lower())
    if be is None:
        return err_result(
            "run_sim", f"Unknown backend '{backend}'.",
            data={"available_backends": sorted(BACKENDS)},
        )
    env_info = probe_eda_env()
    if be.name == "verilator":
        if not env_info["verilator"]["meets_min_version"]:
            return err_result(
                "run_sim",
                f"Verilator requirement unmet: {env_info['verilator']['message']}",
                diagnostics=[{"severity": "ERROR", "code": "E020", "path": "eda_env.verilator",
                              "message": env_info["verilator"]["message"]}],
            )
    else:
        if not be.available():
            return err_result(
                "run_sim",
                f"Backend '{be.name}' selected but its binary '{be.binary}' was not found on PATH.",
                diagnostics=[{"severity": "ERROR", "code": "E020", "path": f"backend.{be.name}",
                              "message": f"{be.binary} not found; install it or use backend=verilator."}],
            )
    if require_slang and not env_info["slang"]["available"]:
        return err_result(
            "run_sim",
            "slang is required (require_slang=true) but not found on PATH.",
            diagnostics=[{"severity": "ERROR", "code": "E021", "path": "eda_env.slang", "message": "slang binary not found."}],
        )

    script_p = Path(sim_script)
    if not script_p.is_file():
        return err_result("run_sim", f"Simulation entry script not found: {sim_script}")

    cmd: List[str] = be.build_cmd(script_p, suite, be.resolve() or "", env_info)

    import os

    run_env = os.environ.copy()
    run_env["VERILATOR"] = str(env_info["verilator"]["path"])
    if seed is not None:
        run_env["SEED"] = str(seed)
    if wait_cycles is not None:
        run_env["WAIT"] = str(wait_cycles)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(script_p.parent),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        combined_to = (exc.stdout or "") + "\n" + (exc.stderr or "") if isinstance(exc.stdout, str) else ""
        diag_to = _auto_diagnose_failure(script_p.parent, combined_to, diagnose_protocols, diagnose_timeout_cycles) if auto_diagnose else None
        return err_result(
            "run_sim",
            f"Simulation timed out after {timeout_sec}s: {exc}",
            data={"timeout": True, "auto_diagnose": diag_to} if diag_to is not None else {},
        )

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    identity = verify_suite_identities(combined, expected_suites) if expected_suites else None
    data = {
        "script": str(script_p.resolve()),
        "suite": suite,
        "backend": be.name,
        "returncode": proc.returncode,
        "eda_env": env_info,
        "suite_identity": identity,
        "stdout_tail": (proc.stdout or "")[-4000:],
        "stderr_tail": (proc.stderr or "")[-2000:],
    }
    if proc.returncode != 0:
        diag = _auto_diagnose_failure(script_p.parent, combined, diagnose_protocols, diagnose_timeout_cycles) if auto_diagnose else None
        if diag is not None:
            data["auto_diagnose"] = diag
        return err_result("run_sim", f"Simulation exited with code {proc.returncode}.", diagnostics=[{"severity": "ERROR", "code": "E022", "path": suite, "message": data["stderr_tail"][:300] or "non-zero exit"}], data=data)
    if identity and not identity["all_verified"]:
        diag = _auto_diagnose_failure(script_p.parent, combined, diagnose_protocols, diagnose_timeout_cycles) if auto_diagnose else None
        if diag is not None:
            data["auto_diagnose"] = diag
        return err_result(
            "run_sim",
            f"Suite identity check failed (missing={identity['missing']}, failed={identity['failed']}).",
            diagnostics=[{"severity": "ERROR", "code": "E023", "path": suite, "message": "Silent skip or failed suite detected."}],
            data=data,
        )
    return ok_result("run_sim", data)


if __name__ == "__main__":
    import sys

    from .cli import run_single_tool

    sys.exit(run_single_tool("run_sim"))
