"""Constants for the Camera Relocalization task."""

from __future__ import annotations

import math
import re

from spatial_gym.core import make_act_idx

# Difficulty -> D score range.
# D = path_length * (1 - weighted_coverage_auc) * (1 - weighted_relevance_auc)
DIFFICULTY_D_RANGES: dict[int, tuple[float, float]] = {
    1: (0.0, 2.0),    # Easy
    2: (2.0, 5.0),    # Medium
    3: (5.0, 30.0),   # Hard
}

# Per-difficulty env step budget. Comfortably above the p95 BFS-path length
# of precomputed (init, goal) pairs (d1 p50/p95 = 7/18, d2 = 12/22, d3 = 21/29)
# so an optimal agent has slack to solve any sampled pair within budget.
DIFFICULTY_MAX_STEPS: dict[int, int] = {1: 20, 2: 30, 3: 40}

# Weighted-FOV-IoU metric: raw IoUs below this threshold are treated as 0;
# values above are linearly rescaled to ``[0, 1]``. Calibrated from the
# all-pair IoU distribution of test_subset (T=0.5 ≈ p95 of stored pairs):
# below this the views barely overlap, so we don't reward partial credit.
FOV_IOU_THRESHOLD: float = 0.5

# 4 cardinal yaw directions, 90-degree increments (East / North / West / South).
YAW_ANGLES = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]

# Forward (dx, dy) per yaw_idx: East=(+1,0), North=(0,+1), West=(-1,0), South=(0,-1).
FORWARD_DX = [1, 0, -1,  0]
FORWARD_DY = [0, 1,  0, -1]

# Direction index mapping for adjacency: East=0, North=1, West=2, South=3.
DIR_MAP: dict[tuple[int, int], int] = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

# Agent-facing actions. Movement multiplier (unsigned) folds into the text regex
# (e.g. ``move_forward 3`` → mult=3). Turns ignore the multiplier.
ACTIONS: tuple[str, ...] = ("move_forward", "turn_left", "turn_right", "turnaround", "done")
# Action name → tensor index (matches BaseVLMEnv's [NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Single regex: (action_name, optional unsigned multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})(?:\s*(\d+))?",
    re.IGNORECASE,
)

# Yaw index delta for rotation actions (mod 4).
TURN_DELTA: dict[int, int] = {
    ACT_IDX["turn_left"]: 1,
    ACT_IDX["turn_right"]: -1,
    ACT_IDX["turnaround"]: 2,
}
