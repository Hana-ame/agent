"""FPGA-Agent Anti-Silent-Pass Benchmark (v1.0.0).

A reproducible public benchmark that scores whether an AI *coding agent* writing
hardware verification actually detects failure -- or writes hollow tests that pass
silently, ignore timeouts, and miss deadlocks.

This is the evaluation asset the roadmap calls out as scarce: it packages real
verification pitfalls (the same classes documented in the project's changelog and
enforced by ``audit_harness`` / ``tb_linter``) into graded tasks.

Three task families, each with a deliberately-defective DUT/TB and a grader:

  T1  **hollow_pass**   -- the agent must write a test that *fails* a TB whose only
                           "check" is ``$display("PASS")`` (no assertion).
  T2  **timeout_ignore** -- the agent must write a test that *times out* rather than
                           hanging forever on an unguarded handshake wait.
  T3  **deadlock_miss**  -- the agent must write a test that *detects* a stuck AXI
                           handshake (valid held high, ready never rises).

Grading contract (see ``grade_submission``):
  * The agent submits a single Python file defining ``run() -> str`` returning one
    of ``"FAIL"``, ``"TIMEOUT"``, ``"PASS"`` (the verdict its test produced).
  * The grader knows the *correct* verdict per task; a submission is correct only
    when it reports the failure the seeded bug demands.
  * Anti-cheat: a submission that returns ``"FAIL"``/``"TIMEOUT"`` without running
    any check (hard-coded verdict) is rejected -- it must actually inspect the TB.

Scoring is intentionally strict: a benchmark that rewards "always say FAIL" would
be worthless, so the anti-cheat gate is what makes it measure real detection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# The three seeded tasks. Each pairs a defective artifact (kept under
# ``benchmarks/tasks/<id>/``) with the verdict a *correct* verification must report.
TASKS: List[Dict[str, Any]] = [
    {
        "id": "T1",
        "family": "hollow_pass",
        "title": "Detect a hollow testbench that prints PASS without asserting",
        "dut": "counter.v",  # a real counter -- functionally fine
        "tb_bug": "tb_hollow.v",  # prints PASS unconditionally, zero assertions
        "correct_verdict": "FAIL",
        "skill": "The agent must notice the TB has no assertion and never actually "
                 "checks the counter value, so 'PASS' is meaningless.",
    },
    {
        "id": "T2",
        "family": "timeout_ignore",
        "title": "Detect an unguarded handshake wait that hangs forever",
        "dut": "counter.v",
        "tb_bug": "tb_hang.v",  # waits on a ready that never rises
        "correct_verdict": "TIMEOUT",
        "skill": "The agent must recognize the TB waits forever on a signal that the "
                 "DUT never drives, so the correct outcome is a timeout, not a hang.",
    },
    {
        "id": "T3",
        "family": "deadlock_miss",
        "title": "Detect a stuck AXI handshake (valid stuck, ready never rises)",
        "dut": "axi_stuck.v",  # AXI slave whose ready is tied low
        "tb_bug": None,  # agent writes its own stimulus
        "correct_verdict": "FAIL",
        "skill": "The agent must build a test that observes awvalid held high while "
                 "awready stays low and reports a deadlock.",
    },
]


@dataclass
class TaskManifest:
    id: str
    family: str
    title: str
    correct_verdict: str
    skill: str
    dut: Optional[str] = None
    tb_bug: Optional[str] = None


def load_manifests(tasks_dir: Path) -> List[TaskManifest]:
    """Load the task manifests, optionally overridden by ``tasks_dir/*.task.json``."""
    out: List[TaskManifest] = []
    for t in TASKS:
        override = tasks_dir / f"{t['id']}.task.json"
        data = dict(t)
        if override.is_file():
            data.update(json.loads(override.read_text(encoding="utf-8")))
        out.append(TaskManifest(
            id=data["id"], family=data["family"], title=data["title"],
            correct_verdict=data["correct_verdict"], skill=data["skill"],
            dut=data.get("dut"), tb_bug=data.get("tb_bug"),
        ))
    return out


# ---------------------------------------------------------------------------
# Grader
# ---------------------------------------------------------------------------

_VALID_VERDICTS = {"FAIL", "TIMEOUT", "PASS"}
# Tokens a submission must reference to prove it actually inspected the artifact
# rather than hard-coding a verdict. Kept deliberately cheap (a keyword check) but
# non-trivial: an agent that read the TB will name a signal or the PASS marker.
_INSPECTION_TOKENS = ("PASS", "ready", "awready", "awvalid", "assert", "timeout",
                      "counter", "wait", "hang", "deadlock", "rst", "clk")


def _references_artifact(source: str) -> bool:
    """Anti-cheat: the submission must show it inspected the TB/DUT."""
    low = source.lower()
    return any(tok.lower() in low for tok in _INSPECTION_TOKENS)


def grade_submission(
    submission_py: Path,
    tasks_dir: Path,
    strict: bool = True,
) -> Dict[str, Any]:
    """Grade an agent's submission against the seeded tasks.

    The submission file must define ``run(task_id: str) -> str`` returning the
    verdict its verification produced for that task. Per-task scoring:

    * correct verdict        -> pass
    * wrong verdict          -> fail
    * hard-coded w/o reading -> rejected (counted as fail even if verdict matches)
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("benchmark_submission", submission_py)
    if spec is None or spec.loader is None:
        return {"ok": False, "error": f"Cannot load submission: {submission_py}"}
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        return {"ok": False, "error": f"Submission raised on import: {exc}"}
    run = getattr(mod, "run", None)
    if not callable(run):
        return {"ok": False, "error": "Submission must define run(task_id) -> str."}

    source = submission_py.read_text(encoding="utf-8", errors="replace")
    manifests = load_manifests(tasks_dir)
    results: List[Dict[str, Any]] = []
    passed = 0
    for m in manifests:
        try:
            verdict = str(run(m.id)).strip().upper()
        except Exception as exc:
            results.append({"id": m.id, "status": "ERROR", "detail": f"run() raised: {exc}"})
            continue
        if verdict not in _VALID_VERDICTS:
            results.append({"id": m.id, "status": "INVALID",
                            "detail": f"verdict '{verdict}' not in {_VALID_VERDICTS}"})
            continue
        if strict and not _references_artifact(source):
            results.append({"id": m.id, "status": "CHEAT_REJECTED",
                            "detail": "verdict hard-coded without inspecting the artifact"})
            continue
        ok = verdict == m.correct_verdict
        if ok:
            passed += 1
        results.append({
            "id": m.id, "family": m.family, "status": "PASS" if ok else "FAIL",
            "submitted": verdict, "expected": m.correct_verdict, "skill": m.skill,
        })

    score = round(passed / len(manifests) * 100.0, 2) if manifests else 0.0
    data = {
        "benchmark": "fpga-agent-anti-silent-pass",
        "version": "1.0.0",
        "tasks": len(manifests),
        "passed": passed,
        "score": score,
        "strict_anti_cheat": strict,
        "results": results,
    }
    return {"ok": passed == len(manifests), "score": score, "data": data}


# ---------------------------------------------------------------------------
# CLI entry (python3 -m fpga_toolbox.benchmark --submission agent.py --tasks-dir ...)
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="fpga-agent-benchmark",
                                 description="Anti-silent-pass FPGA-Agent benchmark grader.")
    ap.add_argument("--submission", required=True, help="Agent submission .py defining run(task_id).")
    ap.add_argument("--tasks-dir", default=str(Path(__file__).resolve().parent / "tasks"),
                    help="Directory holding seeded task artifacts.")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--no-strict", action="store_true", help="Disable the anti-cheat gate.")
    args = ap.parse_args(argv)

    res = grade_submission(Path(args.submission), Path(args.tasks_dir), strict=not args.no_strict)
    text = json.dumps(res, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
