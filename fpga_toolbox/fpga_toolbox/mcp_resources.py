"""MCP resource providers for fpga_toolbox (v0.7.8).

Exposes diagnostic-code and feature tables to MCP clients via the
``resources/read`` handler.  The diagnostic code table is **embedded as a
Python constant** (DIAGNOSTIC_CODES_DATA) and also mirrored to a package data
file (``fpga_toolbox/data/diagnostic_codes.json``) so it survives ``pip
install`` as a wheel -- the original v0.7.7 ``mcp_resources.py`` read
``_ROOT / "docs" / "FEATURES.md"`` from the source tree, which is absent from
installed wheels, causing the resource to silently return an empty table
(exactly the packaging drift described in the v0.7.8 plan).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Embedded diagnostic code table (canonical source; do NOT read from docs/)
# ---------------------------------------------------------------------------
# Each entry: code, severity, category, meaning, typical_action
DIAGNOSTIC_CODES_DATA: List[Dict[str, str]] = [
    # -- Environment / EDA tooling --
    {"code": "E020", "severity": "ERROR", "category": "eda_env",
     "meaning": "Verilator not found or version < 5.040.",
     "action": "Install Verilator >= 5.040 or set VERILATOR / VERILATOR_ROOT."},
    {"code": "E021", "severity": "ERROR", "category": "eda_env",
     "meaning": "slang binary required (require_slang=true) but not on PATH.",
     "action": "Install slang or set PATH."},
    {"code": "E022", "severity": "ERROR", "category": "run_sim",
     "meaning": "Simulation exited with a non-zero return code.",
     "action": "Inspect stderr_tail / stdout_tail in the run_sim result."},
    {"code": "E023", "severity": "ERROR", "category": "run_sim",
     "meaning": "Suite identity check failed: expected suite missing or FAILed.",
     "action": "Investigate silent-skip in sim.sh; cross-check suite names."},
    # -- General boundary errors --
    {"code": "E001", "severity": "ERROR", "category": "general",
     "meaning": "File or path not found.",
     "action": "Verify the path argument resolves to an existing file."},
    {"code": "E030", "severity": "ERROR", "category": "run_mutation",
     "meaning": "Mutation residual guard: mutation not fully restored after run.",
     "action": "The try/finally restore failed; investigate the file that differs."},
    {"code": "E031", "severity": "ERROR", "category": "run_mutation",
     "meaning": "Mutation score below min_score threshold.",
     "action": "Testbench does not kill enough mutants; strengthen assertions."},
    {"code": "E040", "severity": "ERROR", "category": "copy_sandbox",
     "meaning": "Refused to copy: target is the project root or an ancestor.",
     "action": "Choose a sandbox_dir that is not the project root."},
    # -- Testbench lint warnings (C/R/S families) --
    {"code": "C1", "severity": "ERROR", "category": "lint_tb",
     "meaning": "Clocking race: signal driven at posedge of the same clock it samples.",
     "action": "Use non-blocking assignments or shift drive to negedge."},
    {"code": "C2", "severity": "ERROR", "category": "lint_tb",
     "meaning": "Clocking race: concurrent driver on same signal from multiple always blocks.",
     "action": "Merge into a single driver."},
    {"code": "R1", "severity": "ERROR", "category": "lint_tb",
     "meaning": "AXI valid asserted without a timeout / ready monitor.",
     "action": "Add a handshake timeout or watchdog to every valid/ready pair."},
    {"code": "R2", "severity": "ERROR", "category": "lint_tb",
     "meaning": "AXI handshake dropped: valid deasserted before ready.",
     "action": "Hold valid stable until ready is sampled high."},
    {"code": "R3", "severity": "ERROR", "category": "lint_tb",
     "meaning": "AXI READY deasserted without a valid preceding transaction.",
     "action": "Check ready generation logic; gate with a pending-transaction counter."},
    {"code": "R4", "severity": "ERROR", "category": "lint_tb",
     "meaning": "AXI response BVALID/RVALID never asserted after AW/W/AR handshake.",
     "action": "Ensure slave drives response channel; check FSM path to B/R response."},
    {"code": "S1", "severity": "ERROR", "category": "lint_tb",
     "meaning": "Silent-pass pattern: PASS printed without checking any assertion.",
     "action": "Add at least one explicit assertion before printing PASS."},
    {"code": "S2", "severity": "ERROR", "category": "lint_tb",
     "meaning": "Silent-pass pattern: test function returns without checking.",
     "action": "Assert a post-condition or check a read-back value."},
    {"code": "S3", "severity": "ERROR", "category": "lint_tb",
     "meaning": "Silent-pass pattern: $finish before assertions are evaluated.",
     "action": "Move $finish after the assertion block or add explicit checks."},
    # -- Waveform diagnosis (v0.7.8) --
    {"code": "W200", "severity": "ERROR", "category": "diagnose_waveform",
     "meaning": "VCD header contained no $var declarations (empty or non-VCD content).",
     "action": "Verify the waveform file is a valid VCD/FST dump produced by a simulator."},
    {"code": "W201", "severity": "WARNING", "category": "diagnose_waveform",
     "meaning": "First unknown (X/Z) value detected after reset release.",
     "action": "Trace the X propagation to its source register; check reset coverage."},
    {"code": "W202", "severity": "INFO", "category": "diagnose_waveform",
     "meaning": "Reset signal not identified; using t=0 as the analysis window start.",
     "action": "Pass reset_signals explicitly or rename to rst_n/aresetn/presetn."},
    {"code": "W203", "severity": "ERROR", "category": "diagnose_waveform",
     "meaning": "AXI / AXI4-Stream handshake deadlock (valid stuck high, ready held low).",
     "action": "Inspect slave/peer readiness logic; add timeout or fix backpressure."},
    {"code": "W204", "severity": "ERROR", "category": "diagnose_waveform",
     "meaning": "APB deadlock (psel+penable held, pready stuck low).",
     "action": "Inspect APB slave wait-state generation."},
    {"code": "W205", "severity": "ERROR", "category": "diagnose_waveform",
     "meaning": "AHB-Lite deadlock (HTRANS non-IDLE, HREADY held low).",
     "action": "Inspect AHB slave hready response; check multi-master arbitration."},
    # -- SV parser warnings --
    {"code": "W010", "severity": "WARNING", "category": "extract_interfaces",
     "meaning": "RTL file has syntax the builtin parser cannot fully handle.",
     "action": "Install slang for full SystemVerilog AST parsing."},
    {"code": "W011", "severity": "WARNING", "category": "extract_interfaces",
     "meaning": "Interface/modport found but not fully expanded.",
     "action": "Use slang backend or provide an explicit YAML contract."},
    {"code": "W012", "severity": "WARNING", "category": "extract_interfaces",
     "meaning": "Builtin parser degraded to best-effort; some ports may be missing.",
     "action": "Cross-check with slang, or manually verify the YAML contract."},
    {"code": "W013", "severity": "WARNING", "category": "extract_interfaces",
     "meaning": "Parameterized type port width could not be statically determined.",
     "action": "Provide a default parameter override or use slang."},
    {"code": "W050", "severity": "WARNING", "category": "validate_contract",
     "meaning": "Contract field type mismatch or enum out of range.",
     "action": "Fix the YAML contract per VALID_ACCESS_MODES / RESP_CODE_MAP."},
    {"code": "W051", "severity": "WARNING", "category": "validate_contract",
     "meaning": "Contract references a port not found in RTL.",
     "action": "Re-run extract_interfaces and align the port_map."},
    {"code": "W101", "severity": "WARNING", "category": "index_repo",
     "meaning": "Repo index incomplete: \\`include-concatenated file attribution ambiguous.",
     "action": "Provide a filelist or explicit include paths to disambiguate."},
]

# ---------------------------------------------------------------------------
# Resolved at import time so resource reads are cheap.
# ---------------------------------------------------------------------------
_PACKAGE_ROOT = Path(__file__).resolve().parent
# Fallback: read the JSON mirror if it ships with the wheel.
_DATA_MIRROR = _PACKAGE_ROOT / "data" / "diagnostic_codes.json"


def _load_diagnostic_codes() -> List[Dict[str, str]]:
    """Return the diagnostic code table, preferring the JSON mirror for consistency."""
    if _DATA_MIRROR.is_file():
        try:
            loaded = json.loads(_DATA_MIRROR.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                return loaded
        except Exception:
            pass
    return DIAGNOSTIC_CODES_DATA


def diagnostic_codes(category: Optional[str] = None) -> Dict[str, Any]:
    """Return the full diagnostic code table, optionally filtered by category.

    This resource is **embedded in the package** (not read from ``docs/`` at
    runtime), so it returns a complete table even after ``pip install`` into a
    wheel -- fixing the silent-empty-table drift described in v0.7.8.
    """
    entries = _load_diagnostic_codes()
    if category:
        entries = [e for e in entries if e.get("category") == category]
    return {
        "uri": "fpga-toolbox://diagnostics/codes",
        "mimeType": "application/json",
        "count": len(entries),
        "category_filter": category,
        "entries": entries,
    }


def feature_flags() -> Dict[str, Any]:
    """Return the feature/capability table for this build (embedded, not from docs/)."""
    return {
        "uri": "fpga-toolbox://features",
        "mimeType": "application/json",
        "version": _get_version(),
        "features": {
            "tools": {
                "index_repo": "Repo → module/instantiation index",
                "resolve_deps": "BFS transitive dependency closure",
                "copy_sandbox": "Isolated sandbox copy with SHA-256 checksums",
                "extract_interfaces": "RTL port extraction + protocol classification",
                "validate_contract": "YAML/JSON boundary contract validation",
                "emit_testbench": "SV wrapper + SVA bind + cocotb TB generation",
                "normalize_sim_result": "Multi-format sim log → VerificationReport JSON",
                "render_visual_report": "SVG topology + HTML audit dashboard",
                "lint_tb": "TB anti-pitfall linter (C1-C2, R1-R4, S1-S3)",
                "run_sim": "Verilator + slang simulation with suite identity check",
                "run_mutation": "Parameterized mutation testing with residual guard",
                "audit_harness": "Fault-injection self-audit (A1-A6)",
                "diagnose_waveform": "VCD/.vcd.gz/FST waveform diagnosis + reset-window X filter + deadlock scan + slice export",
            },
            "guardrails": {
                "anti_silent_pass": ["S1", "S2", "S3"],
                "handshake_timeout": ["R1", "R2", "R3", "R4"],
                "mutation_residual_guard": True,
                "suite_identity_check": True,
            },
            "waveform_formats": ["vcd", "vcd.gz", "fst (via fst2vcd)"],
            "deadlock_protocols": ["axi4_lite", "axi4_stream", "apb", "ahb_lite"],
            "reset_signals_auto_detect": list(__import__("fpga_toolbox.waveform_diag", fromlist=["RESET_ACTIVE_LOW"]).RESET_ACTIVE_LOW),
        },
    }


def _get_version() -> str:
    try:
        from . import __version__
        return __version__
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Wheel-safe data mirror writer (called at build time or on first import)
# ---------------------------------------------------------------------------

def ensure_data_mirror() -> Path:
    """Write the embedded code table to the package data dir if missing.

    Called from the build step (or tests) to guarantee the JSON mirror exists
    for wheel distribution.
    """
    data_dir = _PACKAGE_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    mirror = data_dir / "diagnostic_codes.json"
    if not mirror.is_file():
        mirror.write_text(json.dumps(DIAGNOSTIC_CODES_DATA, indent=2, ensure_ascii=False), encoding="utf-8")
    return mirror


if __name__ == "__main__":
    import sys
    r = diagnostic_codes()
    print(f"diagnostic_codes: {r['count']} entries")
    sys.exit(0)
