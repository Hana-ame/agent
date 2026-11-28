"""Central tool registry, MCP JSON Schema exporter, and uniform dispatcher (13 atomic tools)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from .core.types import err_result
from .assertion_audit import tool_audit_assertions
from .coi_trace import tool_trace_cone
from .coverage_gate import tool_coverage_gate
from .formal_backend import tool_formal_verify
from .golden_model import tool_gen_golden_model
from .iface_extractor import tool_extract_interfaces
from .mutation_runner import tool_run_mutation
from .repo_indexer import tool_index_repo, tool_resolve_deps
from .result_normalizer import tool_normalize_sim_result
from .stimulus_gen import tool_gen_stimulus
from .protocol_checker import tool_check_protocol
from .qor_compare import tool_compare_qor
from .sandbox_copier import tool_copy_sandbox
from .signoff_report import tool_signoff_report
from .spec_scaffold import tool_scaffold_spec
from .self_auditor import tool_audit_harness
from .sim_runner import tool_run_sim
from .suggest_mutations import tool_suggest_mutations
from .tb_emitter import tool_emit_testbench, tool_validate_contract
from .tb_linter import tool_lint_tb
from .visual_renderer import tool_render_visual_report
from .waveform_diag import tool_diagnose_waveform

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "index_repo": {
        "fn": tool_index_repo,
        "description": "Syntax-parse an RTL repo into a module, instantiation, and header index.",
        "inputSchema": {"type": "object", "properties": {"project_root": {"type": "string"}}, "required": ["project_root"]},
    },
    "resolve_deps": {
        "fn": tool_resolve_deps,
        "description": "Compute BFS transitive dependency closure and DAG edges for a target module.",
        "inputSchema": {
            "type": "object",
            "properties": {"target_module": {"type": "string"}, "repo_index": {"type": "object"}, "project_root": {"type": "string"}},
            "required": ["target_module"],
        },
    },
    "copy_sandbox": {
        "fn": tool_copy_sandbox,
        "description": "Copy resolved RTL/header files into an isolated sandbox with SHA-256 checksums. Preserves relative layout; refuses to target the project root or an ancestor of it, and only auto-cleans marked sandbox directories.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_root": {"type": "string"},
                "relative_files": {"type": "array"},
                "sandbox_dir": {"type": "string"},
                "clean": {"type": "boolean"},
                "force": {"type": "boolean"},
            },
            "required": ["project_root", "relative_files", "sandbox_dir"],
        },
    },
    "extract_interfaces": {
        "fn": tool_extract_interfaces,
        "description": "Parse RTL module ports (builtin or optional slang AST) and classify AXI4-Lite, AXI4-Stream, APB, SV interface/modport, clk/rst, and sideband ports.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rtl_file": {"type": "string"},
                "module_name": {"type": "string"},
                "emit_draft_yaml": {"type": "string"},
                "staged_rtl_files": {"type": "array"},
                "parser_backend": {"type": "string"},
            },
            "required": ["rtl_file"],
        },
    },
    "validate_contract": {
        "fn": tool_validate_contract,
        "description": "Validate YAML/JSON boundary contract (including APB, bitfields, and apb-regfile-spec/v2) and optionally cross-check against live RTL.",
        "inputSchema": {"type": "object", "properties": {"spec_path": {"type": "string"}, "rtl_file": {"type": "string"}}, "required": ["spec_path"]},
    },
    "emit_testbench": {
        "fn": tool_emit_testbench,
        "description": "Compile a validated contract into SV wrapper, SVA+bind checker, and cocotb testbench (with write/readback & stress profile).",
        "inputSchema": {
            "type": "object",
            "properties": {"spec_path": {"type": "string"}, "out_dir": {"type": "string"}, "rtl_file": {"type": "string"}},
            "required": ["spec_path", "out_dir"],
        },
    },
    "normalize_sim_result": {
        "fn": tool_normalize_sim_result,
        "description": "Normalize cocotb JUnit XML, check JSON, SVA logs, and Verilator multi-suite logs into a strict VerificationReport JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "module_name": {"type": "string"},
                "cocotb_results_json": {"type": "string"},
                "sva_log_path": {"type": "string"},
                "verilator_log_path": {"type": "string"},
                "expected_suites": {"type": "array"},
                "coverage_summary": {"type": "object"},
                "mutation_summary": {"type": "object"},
                "out_report_json": {"type": "string"},
            },
            "required": ["module_name"],
        },
    },
    "render_visual_report": {
        "fn": tool_render_visual_report,
        "description": "Render a standalone SVG dependency topology plus an HTML rule-audit dashboard with consistency self-check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "report": {"type": "object"},
                "dep_graph": {"type": "object"},
                "extracted_interfaces": {"type": "array"},
                "out_html_path": {"type": "string"},
            },
            "required": ["report", "dep_graph", "extracted_interfaces", "out_html_path"],
        },
    },
    "lint_tb": {
        "fn": tool_lint_tb,
        "description": "Static anti-pitfall linter for SV testbenches & scripts: clocking races (C1-C2), AXI handshake deadlocks (R1-R4), and silent-pass patterns (S1-S3).",
        "inputSchema": {
            "type": "object",
            "properties": {"target_path": {"type": "string"}, "rules": {"type": "array"}, "strict": {"type": "boolean"}},
            "required": ["target_path"],
        },
    },
    "run_sim": {
        "fn": tool_run_sim,
        "description": (
            "Run Verilator (>= 5.040) + slang simulation with stdbuf log retention and per-suite identity "
            "verification. With auto_diagnose=true, a FAIL/timeout that captured a waveform automatically "
            "runs diagnose_waveform and embeds the root-cause summary into the ToolResult (saves the agent "
            "a multi-round token round-trip)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sim_script": {"type": "string"},
                "suite": {"type": "string"},
                "expected_suites": {"type": "array"},
                "timeout_sec": {"type": "integer"},
                "seed": {"type": "integer"},
                "wait_cycles": {"type": "integer"},
                "require_slang": {"type": "boolean"},
                "auto_diagnose": {"type": "boolean"},
                "diagnose_protocols": {"type": "array"},
                "diagnose_timeout_cycles": {"type": "integer"},
                "backend": {"type": "string"},
            },
            "required": ["sim_script"],
        },
    },
    "run_mutation": {
        "fn": tool_run_mutation,
        "description": "Run parameterized RTL mutation tests with try/finally guaranteed restore and residual-mutation guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workdir": {"type": "string"},
                "mutation_spec": {"type": "string"},
                "test_cmd": {"type": "array"},
                "min_score": {"type": "number"},
                "timeout_sec": {"type": "integer"},
                "only_id": {"type": "string"},
            },
            "required": ["workdir", "mutation_spec", "test_cmd"],
        },
    },
    "audit_harness": {
        "fn": tool_audit_harness,
        "description": "Run fault-injection self-audit verifying that lint, mutation residual guard, normalizer, and sandbox fail loudly.",
        "inputSchema": {"type": "object", "properties": {"strict": {"type": "boolean"}}, "required": []},
    },
    "diagnose_waveform": {
        "fn": tool_diagnose_waveform,
        "description": (
            "Diagnose a simulation waveform dump (VCD / .vcd.gz / FST via fst2vcd): first-X after reset "
            "with a reset-window filter (rst_n/aresetn/presetn auto-detected), protocol deadlock scan "
            "(axi4_lite / axi4_stream / apb / ahb_lite), and optional compact Markdown+ASCII signal slice."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "waveform_path": {"type": "string"},
                "protocols": {"type": "array"},
                "reset_signals": {"type": "array"},
                "clock_signal": {"type": "string"},
                "timeout_cycles": {"type": "integer"},
                "detect_first_x": {"type": "boolean"},
                "max_x_signals": {"type": "integer"},
                "slice_signals": {"type": "array"},
                "slice_window": {"type": "array"},
                "slice_samples": {"type": "integer"},
            },
            "required": ["waveform_path"],
        },
    },
    "suggest_mutations": {
        "fn": tool_suggest_mutations,
        "description": (
            "Auto-generate a mutation spec (run_mutation's file/old/new schema) directly from an RTL file's "
            "structure: comparison/arithmetic/bitwise operators, reset polarity/edge flips, FSM state transitions, "
            "and if-branch inversions -- eliminating the cost of hand-writing mutations.yaml. With coverage_dir "
            "(Verilator annotated *.cov output) candidates on uncovered lines are ranked first (coverage-directed "
            "mutation). Optionally writes the spec to out_spec for direct piping into run_mutation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rtl_file": {"type": "string"},
                "out_spec": {"type": "string"},
                "categories": {"type": "array"},
                "max_per_op": {"type": "integer"},
                "max_total": {"type": "integer"},
                "coverage_dir": {"type": "string"},
            },
            "required": ["rtl_file"],
        },
    },
    "coverage_gate": {
        "fn": tool_coverage_gate,
        "description": (
            "Parse Verilator code-coverage artifacts (coverage.dat / coverage.txt / *.cov from --coverage) into a "
            "uniform line/toggle/branch/FSM structure and enforce minimum-coverage gates, failing loudly when a "
            "metric is below threshold or missing (never silently passing)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "coverage_path": {"type": "string"},
                "min_line": {"type": "number"},
                "min_toggle": {"type": "number"},
                "min_branch": {"type": "number"},
                "min_fsm": {"type": "number"},
                "out_json": {"type": "string"},
            },
            "required": ["coverage_path"],
        },
    },
    "formal_verify": {
        "fn": tool_formal_verify,
        "description": (
            "Lightweight formal verification (BMC or k-induction) over an RTL file's assert/assert-property via "
            "Yosys `sat` (async2sync + -prove-asserts). Fails loud on counterexample, timeout, or zero assertions -- "
            "never silently passing. Optional zero-hard-dependency backend (Yosys probed at runtime)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rtl_file": {"type": "string"},
                "mode": {"type": "string"},
                "maxsteps": {"type": "integer"},
                "top": {"type": "string"},
                "timeout_sec": {"type": "integer"},
                "out_json": {"type": "string"},
                "out_vcd": {"type": "string"},
            },
            "required": ["rtl_file"],
        },
    },
    "trace_cone": {
        "fn": tool_trace_cone,
        "description": (
            "Cone-of-Influence (COI) trace: reverse-trace an anomalous waveform signal back to its RTL drivers. "
            "Builds a Yosys RTLIL signal-dependency graph and walks backwards from the signal to its driving cells "
            "and primary inputs, compressing the root-cause search from 'whole repo' to a handful of driver blocks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rtl_file": {"type": "string"},
                "signal": {"type": "string"},
                "top": {"type": "string"},
                "max_depth": {"type": "integer"},
                "timeout_sec": {"type": "integer"},
                "out_json": {"type": "string"},
            },
            "required": ["rtl_file", "signal"],
        },
    },
    "audit_assertions": {
        "fn": tool_audit_assertions,
        "description": (
            "Assertion-tamper audit: diff a reference (pre-change) testbench against the current one and flag any "
            "assertion that was deleted, rewritten, weakened (== -> !=, lost bound), or disabled ($assertoff/skip) "
            "-- catches an agent weakening its own tests to go green instead of fixing the RTL."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "reference_tb": {"type": "string"},
                "current_tb": {"type": "string"},
                "fail_on_warning": {"type": "boolean"},
            },
            "required": ["reference_tb", "current_tb"],
        },
    },
    "gen_stimulus": {
        "fn": tool_gen_stimulus,
        "description": (
            "Constrained-random register stimulus generator: from a regfile_spec JSON, emit SV stimulus that "
            "respects access modes (never writes RO/RSVD, honors write-masks and reset values), includes boundary "
            "bursts and illegal-address probes, and is deterministic for a given seed (reproducible failures)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {"type": "string"},
                "seed": {"type": "integer"},
                "n_transactions": {"type": "integer"},
                "out_sv": {"type": "string"},
                "out_manifest": {"type": "string"},
            },
            "required": ["spec"],
        },
    },
    "gen_golden_model": {
        "fn": tool_gen_golden_model,
        "description": (
            "Golden Reference Model / Oracle synthesized from a register spec. Dual-blind: reads ONLY the spec, "
            "never the RTL under test, so an RTL bug cannot be mistaken for correct behavior. Models reset/write "
            "(RW/WO/W1C/W1S/RO/RSVD with write-masks) /read semantics and emits a standalone Python scoreboard."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {"type": "string"},
                "out_py": {"type": "string"},
                "out_json": {"type": "string"},
            },
            "required": ["spec"],
        },
    },
    "check_protocol": {
        "fn": tool_check_protocol,
        "description": (
            "Bounded model-check a protocol-editor JSON export (the web_tools/protocol-editor.html 'protocol' "
            "object) in Python: bounded BFS over the enabled rules (HANDSHAKE_STABLE, RESP_TIMEOUT, RESET_SAFE, "
            "IMPLICATION), reporting counterexamples with the failing cycle/signal. This is the roadmap's "
            "'TLA+ / Mini-TLC model纳入同一套契约校验' link. Fail-closed: any violation is a failure."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "protocol_json": {"type": "string"},
                "depth": {"type": "integer"},
                "seed": {"type": "integer"},
                "samples": {"type": "integer"},
                "out_json": {"type": "string"},
            },
            "required": ["protocol_json"],
        },
    },
    "scaffold_spec": {
        "fn": tool_scaffold_spec,
        "description": (
            "Register-spec scaffolding + validation: build a complete, valid regfile_spec from a minimal register "
            "list (auto word-aligned offsets, reset derived from fields per the spec convention) or --check an "
            "existing spec, failing loud on offset collisions, field overlap, out-of-range bits, or bad access modes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "registers": {"type": "array"},
                "module": {"type": "string"},
                "protocol": {"type": "string"},
                "addr_width": {"type": "integer"},
                "data_width": {"type": "integer"},
                "out_spec": {"type": "string"},
                "check_only": {"type": "boolean"},
            },
            "required": ["registers"],
        },
    },
    "signoff_report": {
        "fn": tool_signoff_report,
        "description": (
            "Verification Sign-off Report / Requirements Traceability Matrix (RTM): merge coverage_gate, "
            "run_mutation, normalize_sim_result, and audit_assertions JSON artifacts into one auditable bundle "
            "mapping each requirement to its test/assertion/coverage/mutation evidence, with a fail-closed "
            "GO/NO-GO decision (missing evidence is a gap, never an implicit pass)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "requirements": {"type": "string"},
                "coverage_json": {"type": "string"},
                "mutation_json": {"type": "string"},
                "simulation_json": {"type": "string"},
                "assertion_audit_json": {"type": "string"},
                "protocol_json": {"type": "string"},
                "out_json": {"type": "string"},
            },
            "required": ["requirements"],
        },
    },
    "compare_qor": {
        "fn": tool_compare_qor,
        "description": (
            "Cross-version QoR regression comparison: diff a baseline vs current VerificationReport and flag "
            "overall-status flips, pass-rate drops, new failing checks, coverage regressions/floor violations, and "
            "mutation-score drops. Fail-closed: a missing current artifact is a gap, never an implicit pass."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": {"type": "string"},
                "current": {"type": "string"},
                "cov_floor": {"type": "number"},
                "mut_floor": {"type": "number"},
                "out_json": {"type": "string"},
            },
            "required": ["baseline", "current"],
        },
    },
}


def list_tool_schemas() -> List[Dict[str, Any]]:
    return [{"name": k, "description": v["description"], "inputSchema": v["inputSchema"]} for k, v in TOOL_REGISTRY.items()]


def call_tool(tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    if tool_name not in TOOL_REGISTRY:
        return err_result(tool_name, f"Unknown tool '{tool_name}'.")
    fn: Callable[..., Dict[str, Any]] = TOOL_REGISTRY[tool_name]["fn"]
    try:
        return fn(**params)
    except Exception as exc:
        return err_result(tool_name, str(exc))
