"""Constants specific to the Camera Relocalization task.

Shared environmental primitives (``PoseState`` / ``YAW_ANGLES`` /
``FORWARD_DX/DY`` / ``ACTION_HELP_TEMPLATE``) live in
:mod:`spatial_gym.environmental.constants`.
"""

from __future__ import annotations

import re

from spatial_gym.core import make_act_idx


# Joint (D-score, BFS-path-length) tier filter. Preprocess tags each pair with
# the first tier matching both ``d_range`` and ``len_range``; mismatches dropped.
# D = path_length * (1 - weighted_coverage_auc) * (1 - weighted_relevance_auc).
DIFFICULTY_CONSTRAINTS: dict[int, dict[str, tuple]] = {
    1: {"d_range": (0.0, 1.5),  "len_range": (1, 6)},
    2: {"d_range": (1.5, 2.5),  "len_range": (7, 11)},
    3: {"d_range": (2.5, 5.0),  "len_range": (12, 20)},
}

# Per-tier env step budget; sized above each tier's p95 BFS path length.
DIFFICULTY_MAX_STEPS: dict[int, int] = {1: 15, 2: 20, 3: 30}

# Agent-facing actions. Movement multiplier (unsigned) folds into the text regex
# (e.g. ``move_forward 3`` → mult=3). Turns ignore the multiplier.
ACTIONS: tuple[str, ...] = ("move_forward", "turn_left", "turn_right", "turn_back", "done")
# Action name → tensor index (matches BaseMultiTurnVLMEnv's [NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Single regex: (action_name, optional unsigned multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})\b(?:\s*(\d+))?",
    re.IGNORECASE,
)
