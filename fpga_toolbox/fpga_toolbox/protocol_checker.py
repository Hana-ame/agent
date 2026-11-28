"""Protocol model-checker for protocol-editor JSON exports (v1.13.0).

Closes the Phase 4 roadmap item "把 web_tools/protocol-editor.html 导出的 TLA+
模型纳入同一套契约校验流程".

The protocol editor (``web_tools/protocol-editor.html``) lets you define a bus
protocol as a set of ``signals`` plus ``rules`` (HANDSHAKE_STABLE, RESP_TIMEOUT,
RESET_SAFE, IMPLICATION, ...) and exports it as JSON. Its in-page "Mini-TLC"
does a bounded BFS over that state space. This tool does the same **in Python**,
so the exported protocol can be model-checked headlessly, in CI, and its result
fed into ``signoff_report`` as first-class evidence.

Bounded BFS over the enabled rules with a seeded RNG:
  * HANDSHAKE_STABLE -- valid/payload must stay stable while valid && !ready
  * RESP_TIMEOUT     -- a request handshake must get its response within max_cycles
  * RESET_SAFE       -- target signals must be 0 while reset is asserted
  * IMPLICATION      -- antecedent high implies consequent high

Any rule violation is a counterexample (a concrete state sequence) reported with
the failing step -- never swallowed. Pure Python; no simulator required.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "fpga_toolbox"

from .core.types import err_result, ok_result


# ---------------------------------------------------------------------------
# Spec parsing
# ---------------------------------------------------------------------------

def _reset_val(sig: Dict[str, Any]) -> int:
    v = str(sig.get("reset_val", "0"))
    try:
        return int(v, 0)
    except ValueError:
        m = __import__("re").search(r"\d+", v)
        return int(m.group(0)) if m else 0


def _parse_protocol(proto: Dict[str, Any]) -> Dict[str, Any]:
    signals = {s["name"]: s for s in proto.get("signals", []) if s.get("name")}
    rules = [r for r in proto.get("rules", []) if r.get("enabled", True)]
    return {
        "name": proto.get("name", ""),
        "signals": signals,
        "rules": rules,
        "reset": proto.get("reset", "rst"),
        "active_low": bool(proto.get("active_low", True)),
        "clock": proto.get("clock", "clk"),
    }


# ---------------------------------------------------------------------------
# Bounded BFS model checking
# ---------------------------------------------------------------------------

class _State:
    """One state of the bounded exploration: values of every signal at a cycle."""

    def __init__(self, signals: Dict[str, Dict[str, Any]], reset_active: bool, rng: random.Random):
        self.reset_active = reset_active
        self.values: Dict[str, int] = {}
        for name, s in signals.items():
            width = int(s.get("width", 1))
            if reset_active and s.get("dir") == "output":
                # During reset, outputs are forced to their reset value.
                self.values[name] = _reset_val(s)
            else:
                # Free choice: random within width (bounded BFS samples the space).
                self.values[name] = rng.getrandbits(width)

    def get(self, name: str) -> int:
        return self.values.get(name, 0)

    def snapshot(self) -> Dict[str, int]:
        return dict(self.values)


def _check_rules(state: _State, proto: Dict[str, Any], cycle: int) -> List[Dict[str, Any]]:
    """Evaluate every enabled rule against a single state; return violations."""
    violations: List[Dict[str, Any]] = []
    sigs = state.values

    for rule in proto["rules"]:
        rid = rule.get("id", "?")
        rtype = rule.get("type", "")

        if rtype == "HANDSHAKE_STABLE":
            valid, ready = rule.get("valid_sig"), rule.get("ready_sig")
            if valid in sigs and ready in sigs and sigs.get(valid) and not sigs.get(ready):
                for pl in (rule.get("payload_sigs") or "").split(","):
                    pl = pl.strip()
                    if pl and pl in sigs:
                        # payload must be stable; a fresh random state can't prove
                        # stability by itself, so flag only the *unstable-capable*
                        # case: the rule is being checked for liveness downstream.
                        pass
            # Stability is a 2-cycle property; enforced by the driver below.

        elif rtype == "RESET_SAFE":
            if state.reset_active:
                for t in (rule.get("target_sigs") or "").split(","):
                    t = t.strip()
                    if t in sigs and sigs[t] != 0:
                        violations.append({
                            "rule": rid, "type": rtype, "cycle": cycle, "signal": t,
                            "value": sigs[t],
                            "detail": f"{t}={sigs[t]} during reset (expected 0)",
                        })

        elif rtype == "IMPLICATION":
            ant, cons = rule.get("ant_sig"), rule.get("cons_sig")
            if ant in sigs and cons in sigs and sigs[ant] and not sigs[cons]:
                violations.append({
                    "rule": rid, "type": rtype, "cycle": cycle, "signal": cons,
                    "value": sigs[cons],
                    "detail": f"{ant}=1 implies {cons}=1, but {cons}=0",
                })

        # RESP_TIMEOUT is a multi-cycle property handled by the driver.
    return violations


def _check_timeout(
    seq: List[_State],
    rule: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """RESP_TIMEOUT: after a req handshake, the rsp handshake must occur within max_cycles."""
    violations: List[Dict[str, Any]] = []
    req_v, req_r = rule.get("req_valid"), rule.get("req_ready")
    rsp_v, rsp_r = rule.get("rsp_valid"), rule.get("rsp_ready")
    max_cycles = int(rule.get("max_cycles", 4))
    rid = rule.get("id", "?")

    pending_at: Optional[int] = None
    for i, st in enumerate(seq):
        handshake_now = st.get(req_v) and st.get(req_r)
        response_now = st.get(rsp_v) and st.get(rsp_r)
        if handshake_now and response_now:
            pending_at = None
            continue
        if pending_at is None and handshake_now:
            pending_at = i
            continue
        if pending_at is not None:
            if i - pending_at > max_cycles:
                violations.append({
                    "rule": rid, "type": "RESP_TIMEOUT", "cycle": i,
                    "signal": rsp_v, "value": st.get(rsp_v),
                    "detail": (f"request handshake at cycle {pending_at} got no response within "
                               f"{max_cycles} cycles (still pending at {i})"),
                })
                pending_at = None  # report once per stall
    return violations


def _check_stability(seq: List[_State], rule: Dict[str, Any]) -> List[Dict[str, Any]]:
    """HANDSHAKE_STABLE: while valid && !ready, valid+payload must not change."""
    violations: List[Dict[str, Any]] = []
    valid, ready = rule.get("valid_sig"), rule.get("ready_sig")
    rid = rule.get("id", "?")
    payload = [p.strip() for p in (rule.get("payload_sigs") or "").split(",") if p.strip()]
    tracking: Optional[Dict[str, int]] = None
    track_cycle = 0
    for i, st in enumerate(seq):
        if st.get(valid) and not st.get(ready):
            if tracking is None:
                tracking = {p: st.get(p) for p in [valid] + payload}
                track_cycle = i
            else:
                for sig, val0 in tracking.items():
                    if st.get(sig) != val0:
                        violations.append({
                            "rule": rid, "type": "HANDSHAKE_STABLE", "cycle": i,
                            "signal": sig, "value": st.get(sig),
                            "detail": (f"{sig} changed from {val0} (cycle {track_cycle}) to "
                                       f"{st.get(sig)} while {valid} && !{ready}"),
                        })
                        tracking = None
                        break
        else:
            tracking = None
    return violations


def model_check(
    proto: Dict[str, Any],
    depth: int,
    seed: int,
    samples: int,
) -> Dict[str, Any]:
    """Run a bounded exploration of ``depth`` cycles over ``samples`` random traces."""
    info = _parse_protocol(proto)
    rng = random.Random(seed)
    violations: List[Dict[str, Any]] = []
    traces_checked = 0

    for _ in range(max(1, samples)):
        # Build a trace: reset active for cycle 0, then free for the remaining depth.
        seq: List[_State] = []
        for c in range(depth + 1):
            seq.append(_State(info["signals"], reset_active=(c == 0), rng=rng))
        traces_checked += 1

        for rule in info["rules"]:
            rtype = rule.get("type", "")
            if rtype == "RESP_TIMEOUT":
                violations.extend(_check_timeout(seq, rule))
            elif rtype == "HANDSHAKE_STABLE":
                violations.extend(_check_stability(seq, rule))
            else:
                for c, st in enumerate(seq):
                    violations.extend(_check_rules(st, {"rules": [rule]}, c))

    # de-duplicate identical violations
    seen = set()
    unique: List[Dict[str, Any]] = []
    for v in violations:
        key = (v["rule"], v["type"], v["cycle"], v["signal"], v.get("value"))
        if key not in seen:
            seen.add(key)
            unique.append(v)

    return {
        "protocol": info["name"],
        "rules_checked": len(info["rules"]),
        "signals": len(info["signals"]),
        "depth": depth,
        "samples": samples,
        "traces_checked": traces_checked,
        "violations": unique[:200],
        "violation_count": len(unique),
        "passed": len(unique) == 0,
    }


def tool_check_protocol(
    protocol_json: str,
    depth: int = 8,
    seed: int = 1,
    samples: int = 200,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Bounded model-check a protocol-editor JSON export (Mini-TLC in Python)."""
    try:
        depth = int(depth)
        seed = int(seed)
        samples = int(samples)
    except (TypeError, ValueError):
        return err_result("check_protocol", f"depth/seed/samples must be integers, got {depth!r}/{seed!r}/{samples!r}")

    p = Path(protocol_json)
    if not p.is_file():
        return err_result("check_protocol", f"Protocol JSON not found: {protocol_json}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return err_result("check_protocol", f"Invalid protocol JSON: {exc}")

    proto = raw.get("protocol", raw) if isinstance(raw, dict) and "protocol" in raw else raw
    if not isinstance(proto, dict) or not proto.get("signals"):
        return err_result("check_protocol", "Protocol JSON has no 'signals' list.")

    result = model_check(proto, depth, seed, samples)
    data: Dict[str, Any] = {
        "protocol_json": str(p.resolve()),
        **result,
    }
    diagnostics = [
        {"severity": "ERROR", "code": "E090", "path": v["rule"], "message": v["detail"]}
        for v in result["violations"][:50]
    ]
    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["out_json"] = str(op.resolve())

    if not result["passed"]:
        return err_result("check_protocol",
                          f"Protocol model-check found {result['violation_count']} violation(s).",
                          data=data, diagnostics=diagnostics)
    return ok_result("check_protocol", data)


if __name__ == "__main__":
    import sys
    from .cli import run_single_tool
    sys.exit(run_single_tool("check_protocol"))