"""Unit tests for Novel Path Discovery — parser, keyframe extraction,
``format_executed``, and metric ``turn_count`` source-of-truth.

Pure-Python tests (no IsaacSim / torch / gymnasium dependency); stubs out
``spatial_gym.core`` so ``constants.py`` + ``demo_utils.py`` can be loaded
standalone. Cases lock the Phase C audit fixes:

- **A. `_parse_sequence` strict grammar** (Opus round 2 M1):
  rejects multiplier on non-``move_forward`` actions; rejects ``mult < 1``;
  rejects empty / K > K_MAX / bad token; accepts ASCII + full-width comma.

- **B. `format_executed` per-turn feedback** (Phase C audit M1):
  full execution / blocked / partial-goal / dropped-after-goal cases.

- **C. Metric `turn_count` source-of-truth** (Opus round 2 H1):
  metric reads ``extras["turn_count"]`` (NOT ``len(real_turns(traj))``),
  so NOOP / parse-fail turns are counted.

- **D. `extract_keyframes` worst-case** (Opus round 3 B2):
  with shape constraints (max 3 consec forwards, min 4 turns) and
  ``L_demo ≤ 21``, the keyframe count never exceeds ``K_MAX_KEYFRAMES = 22``.

Usage::

    python tests_jingwen/novel_path_discovery/test_npd_parse.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Stub spatial_gym.core so constants.py can import make_act_idx without
# pulling in IsaacLab / gymnasium / torch. Also stub spatial_gym.core.metrics
# for the metric-source-of-truth tests below.
# ---------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[2]
PKG_DIR = REPO / "source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery"


@dataclass
class RunMetrics:
    scalars: dict = field(default_factory=dict)
    per_env: list = field(default_factory=list)


class BaseTaskMetrics:
    def compute(self, trajectories, task_settings=None, episode_info=None):
        return RunMetrics()

    def real_turns(self, traj):
        # Match production ``BaseTaskMetrics.real_turns`` — orchestrator writes
        # ``parsed_action`` (orchestrator.py:117), not ``action``.
        return [t for t in traj if t.get("parsed_action") not in (None, "NOOP")]


def _setup_stubs() -> None:
    sg = types.ModuleType("spatial_gym")
    sg_core = types.ModuleType("spatial_gym.core")
    sg_core.make_act_idx = lambda actions: {a: i + 1 for i, a in enumerate(actions)}
    sg_core_metrics = types.ModuleType("spatial_gym.core.metrics")
    sg_core_metrics.BaseTaskMetrics = BaseTaskMetrics
    sg_core_metrics.RunMetrics = RunMetrics

    # ``novel_path_discovery_metrics`` imports ``extract_answer_tag`` from
    # core utils — stub the subpackage with the production regex so the
    # behaviour matches production end-to-end.
    sg_core_utils = types.ModuleType("spatial_gym.core.utils")
    sg_core_utils.__path__ = []
    sg_core.utils = sg_core_utils
    sg_core_utils_answer = types.ModuleType("spatial_gym.core.utils.answer_tag")
    import re as _re
    _tag_re = _re.compile(
        r"<answer\s*>\s*(.*?)\s*</answer\s*>", _re.IGNORECASE | _re.DOTALL,
    )

    def extract_answer_tag(text):
        if not text:
            return None
        matches = _tag_re.findall(text)
        return matches[-1].strip() if matches else None

    sg_core_utils_answer.extract_answer_tag = extract_answer_tag

    sys.modules["spatial_gym"] = sg
    sys.modules["spatial_gym.core"] = sg_core
    sys.modules["spatial_gym.core.metrics"] = sg_core_metrics
    sys.modules["spatial_gym.core.utils"] = sg_core_utils
    sys.modules["spatial_gym.core.utils.answer_tag"] = sg_core_utils_answer

    pkg = types.ModuleType("npd_test_pkg")
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules["npd_test_pkg"] = pkg


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"npd_test_pkg.{name}", str(PKG_DIR / f"{name}.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# A — `_parse_sequence` strict grammar tests.
# ---------------------------------------------------------------------------

def _parse_sequence_reference(text, const):
    """Re-implementation of ``novel_path_discovery_env._parse_sequence``.

    Mirrors the production parser exactly — including the
    ``extract_answer_tag(text) or text`` scope step — so cases with
    ``<answer>...</answer>`` wrappers exercise the same path. Lives in this
    test file so the suite runs without an IsaacLab-capable env.

    Maintenance: any change to production ``_parse_sequence`` must be
    mirrored here, or these cases will pass against a stale parser while
    production silently breaks.
    """
    from spatial_gym.core.utils.answer_tag import extract_answer_tag
    scope = extract_answer_tag(text) or text
    tokens = [t for t in const.TOKEN_SEP_RE.split(scope.strip()) if t.strip()]
    if not tokens or len(tokens) > const.K_MAX:
        return None
    out = []
    for tok in tokens:
        m = const.ACTION_RE.fullmatch(tok.strip())
        if not m:
            return None
        name = m.group(1).lower()
        arg = m.group(2)
        if arg is not None and name != "move_forward":
            return None
        mult = int(arg) if arg else 1
        if mult < 1:
            return None
        out.append((name, mult))
    return out


def test_parse_sequence(const) -> list[tuple[str, bool, str]]:
    cases = [
        ("A1 single",            "move_forward",        [("move_forward", 1)]),
        ("A2 with mult",         "move_forward 3",      [("move_forward", 3)]),
        ("A3 turn no arg",       "turn_left",           [("turn_left", 1)]),
        ("A4 turn_left 3 reject (M1)",  "turn_left 3",          None),
        ("A5 turn_right 2 reject (M1)", "turn_right 2",         None),
        ("A6 turn_back 5 reject (M1)",  "turn_back 5",          None),
        ("A7 move_forward 0 reject (mult<1)", "move_forward 0", None),
        ("A8 mid-seq",
            "move_forward 2, turn_left, move_forward 3",
            [("move_forward", 2), ("turn_left", 1), ("move_forward", 3)]),
        ("A9 full-width comma",
            "move_forward 2，turn_left",
            [("move_forward", 2), ("turn_left", 1)]),
        ("A10 K=K_MAX boundary OK",
            ", ".join(["turn_left"] * const.K_MAX),
            [("turn_left", 1)] * const.K_MAX),
        ("A11 K=K_MAX+1 reject",
            ", ".join(["turn_left"] * (const.K_MAX + 1)),
            None),
        ("A12 bad token",        "move_forwardX",       None),
        ("A13 empty",            "",                    None),
        ("A14 <answer> wrapper",
            "<answer>move_forward 3</answer>",
            [("move_forward", 3)]),
        ("A15 <answer> with junk prefix",
            "Let me think... <answer>turn_left</answer>",
            [("turn_left", 1)]),
        ("A16 <answer> multi-token chain",
            "<answer>turn_back, move_forward 2</answer>",
            [("turn_back", 1), ("move_forward", 2)]),
    ]
    results: list[tuple[str, bool, str]] = []
    for label, text, expected in cases:
        actual = _parse_sequence_reference(text, const)
        ok = actual == expected
        results.append((label, ok, f"input={text!r}  actual={actual}  expected={expected}"))
    return results


# ---------------------------------------------------------------------------
# B — `format_executed` tests (Phase C audit M1 fix).
# ---------------------------------------------------------------------------

def test_format_executed(demo_utils) -> list[tuple[str, bool, str]]:
    cases = [
        # (label, sequence, walked, blocked, expected_executed, expected_failed)
        (
            "B1 full execution",
            [("move_forward", 2), ("turn_left", 1), ("move_forward", 1)],
            4, False,
            "move_forward 2, turn_left, move_forward",
            "",
        ),
        (
            "B2 blocked mid-seq (cost > remaining)",
            [("move_forward", 3), ("turn_left", 1), ("move_forward", 5)],
            4, True,
            "move_forward 3, turn_left",
            ". Failed: move_forward 5 (blocked by wall)",
        ),
        (
            "B3 partial-goal walk (mid-action goal entry)",
            [("move_forward", 5)],
            3, False,
            "move_forward 5",
            "",
        ),
        (
            "B4 turn-only sequence (no walked cells contribution)",
            [("turn_left", 1), ("turn_right", 1)],
            2, False,
            "turn_left, turn_right",
            "",
        ),
        (
            "B5 parse-fail (sequence=None) → '(none)'",
            None, 0, False,
            "(none)",
            "",
        ),
        (
            "B6 blocked at first token → executed='(none)' + failed clause",
            [("move_forward", 3)],
            0, True,
            "(none)",
            ". Failed: move_forward 3 (blocked by wall)",
        ),
    ]
    results: list[tuple[str, bool, str]] = []
    for label, seq, walked, blocked, exp_exec, exp_fail in cases:
        actual_exec, actual_fail = demo_utils.format_executed(seq, walked, blocked)
        ok = (actual_exec == exp_exec) and (actual_fail == exp_fail)
        results.append((
            label, ok,
            f"seq={seq!r} walked={walked} blocked={blocked} "
            f"→ ({actual_exec!r}, {actual_fail!r}) vs exp ({exp_exec!r}, {exp_fail!r})",
        ))
    return results


# ---------------------------------------------------------------------------
# C — Metric ``turn_count`` source-of-truth (Opus round 2 H1).
# ---------------------------------------------------------------------------

def test_metric_turn_count_source(metrics_mod) -> list[tuple[str, bool, str]]:
    M = metrics_mod.NovelPathDiscoveryMetrics()

    # C1: 5-turn traj with 1 NOOP/parse-fail (turn 3) — metric must read
    # extras["turn_count"] = 5 (not the filtered real_turns count = 4).
    # Uses production key ``parsed_action`` (orchestrator.py:117).
    traj_with_noop = [
        {"parsed_action": "move_forward", "extras": {"walked_cells": 2, "turn_count": 1, "step_count": 2}, "success": False},
        {"parsed_action": "turn_left",    "extras": {"walked_cells": 1, "turn_count": 2, "step_count": 3}, "success": False},
        {"parsed_action": "NOOP",         "extras": {"walked_cells": 0, "turn_count": 3, "step_count": 3}, "success": False},
        {"parsed_action": "move_forward", "extras": {"walked_cells": 2, "turn_count": 4, "step_count": 5}, "success": False},
        {"parsed_action": "move_forward", "extras": {"walked_cells": 2, "turn_count": 5, "step_count": 7}, "success": True},
    ]
    ep = {"per_env": [{"L_opt": 7, "L_demo": 10}]}
    r1 = M.compute([traj_with_noop], episode_info=ep)
    c1_ok = r1.per_env[0]["turns"] == 5

    # C2: ``turn_eff`` uses the extras turn_count (5) → 1/(1+0.05*4)=0.8333,
    # not the filtered count (4) → 1/(1+0.05*3)=0.8696.
    expected_turn_eff = round(1.0 / (1.0 + 0.05 * 4), 4)
    c2_ok = r1.per_env[0]["turn_eff"] == expected_turn_eff

    # C3: legacy fallback — traj WITHOUT extras["turn_count"] → falls back
    # to ``len(real_turns)``.
    traj_no_extras = [
        {"parsed_action": "move_forward", "success": False},
        {"parsed_action": "turn_left",    "success": False},
        {"parsed_action": "move_forward", "success": True, "extras": {"step_count": 5}},
    ]
    r2 = M.compute([traj_no_extras], episode_info=ep)
    c3_ok = r2.per_env[0]["turns"] == 3

    return [
        ("C1 turns from extras (5 incl. NOOP)", c1_ok,
         f"got turns={r1.per_env[0]['turns']}, expected 5"),
        ("C2 turn_eff uses 5-turn count", c2_ok,
         f"got turn_eff={r1.per_env[0]['turn_eff']}, expected {expected_turn_eff}"),
        ("C3 legacy fallback to real_turns", c3_ok,
         f"got turns={r2.per_env[0]['turns']}, expected 3"),
    ]


# ---------------------------------------------------------------------------
# D — ``extract_keyframes`` worst-case (Opus round 3 B2 derivation).
# ---------------------------------------------------------------------------

def test_extract_keyframes_bound(demo_utils, const) -> list[tuple[str, bool, str]]:
    K_CAP = const.K_MAX_KEYFRAMES  # 22 post Opus round 3
    FCAP = const.KEYFRAME_FORWARD_CAP  # 3

    # D1: worst-case path — every sub-step is its own keyframe (alternating
    # forwards + turns at single-step granularity so no 3-run merge ever
    # triggers). L_demo = 21 sub-steps → K = 22 keyframes.
    # Construct: F T F T F T F T F T F T F T F T F T F T F = 11 F + 10 T = 21.
    path = [(0, 0, 0)]   # start at origin, east
    x, y, yaw = 0, 0, 0
    DX = [1, 0, -1, 0]; DY = [0, 1, 0, -1]
    for i in range(11):
        # forward 1 step (each = 2 grid cells)
        x += 2 * DX[yaw]; y += 2 * DY[yaw]
        path.append((x, y, yaw))
        if i < 10:   # interleave 10 turns
            yaw = (yaw + 1) % 4
            path.append((x, y, yaw))
    L_demo = len(path) - 1
    kfs = demo_utils.extract_keyframes(path, cap=FCAP)
    d1_ok = (L_demo == 21) and (len(kfs) == 22) and (len(kfs) <= K_CAP)

    # D2: best-case path — all forwards merged in 3-runs. L_demo = 21 with
    # mostly-merged forwards: F3 T F3 T F3 T F3 T F3 (15 F in 5 chunks + 4 T).
    # That's L_demo=19, but illustrates the merge — K = 1 + 5 chunks + 4 T = 10.
    path2 = [(0, 0, 0)]
    x, y, yaw = 0, 0, 0
    for chunk in range(5):
        for _ in range(3):  # 3 consecutive forwards merge into 1 keyframe
            x += 2 * DX[yaw]; y += 2 * DY[yaw]
            path2.append((x, y, yaw))
        if chunk < 4:
            yaw = (yaw + 1) % 4
            path2.append((x, y, yaw))
    L_demo2 = len(path2) - 1
    kfs2 = demo_utils.extract_keyframes(path2, cap=FCAP)
    # 5 forward chunks → 5 keyframes, 4 turns → 4 keyframes, + start = 10 total.
    d2_ok = (L_demo2 == 19) and (len(kfs2) == 10)

    return [
        ("D1 worst-case L=21 → K=22 ≤ K_CAP", d1_ok,
         f"L_demo={L_demo} K={len(kfs)} (cap={K_CAP})"),
        ("D2 best-case 3-run merge → K=10", d2_ok,
         f"L_demo={L_demo2} K={len(kfs2)}"),
    ]


# ---------------------------------------------------------------------------
# Runner.
# ---------------------------------------------------------------------------

def main() -> int:
    _setup_stubs()
    const = _load("constants")
    demo_utils = _load("demo_utils")
    metrics_mod = _load("novel_path_discovery_metrics")

    sections = [
        ("A. _parse_sequence (strict grammar)", test_parse_sequence(const)),
        ("B. format_executed",                  test_format_executed(demo_utils)),
        ("C. metric turn_count source",         test_metric_turn_count_source(metrics_mod)),
        ("D. extract_keyframes bound",          test_extract_keyframes_bound(demo_utils, const)),
    ]

    n_pass = 0
    n_fail = 0
    print()
    for section_name, results in sections:
        print(f"── {section_name} ──")
        for label, ok, info in results:
            status = "✓ PASS" if ok else "✗ FAIL"
            print(f"  {status}  {label}")
            if not ok:
                print(f"           {info}")
            if ok: n_pass += 1
            else:  n_fail += 1
        print()

    total = n_pass + n_fail
    print(f"Result: {n_pass}/{total} passed.")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
