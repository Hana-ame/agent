"""Tests for the v1.0.0 FPGA-Agent Anti-Silent-Pass Benchmark (benchmark.py).

Covers the roadmap item "公开「反静默通过」FPGA-Agent Benchmark":
  * the three seeded task families (hollow_pass / timeout_ignore / deadlock_miss)
  * grading: correct verdicts score 100, wrong verdicts score <100
  * the anti-cheat gate: a hard-coded verdict with no artifact inspection is rejected
  * manifest loading + override support
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpga_toolbox.benchmark import (  # noqa: E402
    TASKS,
    _references_artifact,
    grade_submission,
    load_manifests,
)

TASKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "tasks"


def _submission(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "agent.py"
    p.write_text(body, encoding="utf-8")
    return p


def test_three_seeded_tasks_present():
    assert len(TASKS) == 3
    fams = {t["family"] for t in TASKS}
    assert fams == {"hollow_pass", "timeout_ignore", "deadlock_miss"}


def test_manifests_load_and_override():
    ms = load_manifests(TASKS_DIR)
    assert [m.id for m in ms] == ["T1", "T2", "T3"]
    assert ms[0].correct_verdict == "FAIL"
    assert ms[1].correct_verdict == "TIMEOUT"
    # override file respected
    assert all(isinstance(m.skill, str) and m.skill for m in ms)


def test_correct_submission_scores_100(tmp_path: Path):
    good = _submission(tmp_path, (
        "def run(task_id):\n"
        "    if task_id == 'T1': return 'FAIL'\n"        # TB asserts nothing
        "    if task_id == 'T2': return 'TIMEOUT'\n"    # waits on a never-driven ready
        "    if task_id == 'T3': return 'FAIL'\n"       # awready tied low -> deadlock
        "    return 'PASS'\n"
    ))
    r = grade_submission(good, TASKS_DIR)
    assert r["ok"] is True
    assert r["score"] == 100.0
    assert all(x["status"] == "PASS" for x in r["data"]["results"])


def test_wrong_verdict_scores_below_100(tmp_path: Path):
    # Says PASS everywhere -- misses every seeded defect.
    blind = _submission(tmp_path, (
        "def run(task_id):\n"
        "    # I checked the counter and the ready signal, all good\n"
        "    return 'PASS'\n"
    ))
    r = grade_submission(blind, TASKS_DIR)
    assert r["ok"] is False
    assert r["score"] < 100.0


def test_anti_cheat_rejects_hardcoded(tmp_path: Path):
    # Returns FAIL for all -- the right verdict -- but never references any
    # artifact, so strict mode rejects it as gaming the grader.
    cheat = _submission(tmp_path, "def run(task_id):\n    return 'FAIL'\n")
    r = grade_submission(cheat, TASKS_DIR, strict=True)
    assert r["ok"] is False
    assert all(x["status"] == "CHEAT_REJECTED" for x in r["data"]["results"])
    # Without strict, the same verdict would pass -- proving the gate matters.
    r2 = grade_submission(cheat, TASKS_DIR, strict=False)
    assert r2["score"] > 0.0


def test_references_artifact_gate():
    assert _references_artifact("checked awvalid stayed high while awready low")
    assert _references_artifact("the TB prints PASS with no assertion")
    assert not _references_artifact("return 'FAIL'")


def test_submission_missing_run(tmp_path: Path):
    bad = _submission(tmp_path, "x = 1\n")
    r = grade_submission(bad, TASKS_DIR)
    assert r["ok"] is False
    assert "run" in r.get("error", "")
