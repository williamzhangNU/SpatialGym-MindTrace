"""Constants for the Camera Relocalization task."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from spatial_gym.core import StateNode, make_act_idx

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
ACTIONS: tuple[str, ...] = ("move_forward", "turn_left", "turn_right", "turn_back", "done")
# Action name → tensor index (matches BaseMultiTurnVLMEnv's [NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Single regex: (action_name, optional unsigned multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})\b(?:\s*(\d+))?",
    re.IGNORECASE,
)

# Yaw index delta for rotation actions (mod 4).
TURN_DELTA: dict[int, int] = {
    ACT_IDX["turn_left"]: 1,
    ACT_IDX["turn_right"]: -1,
    ACT_IDX["turn_back"]: 2,
}


# Shared action help; consumer fills ``{step}``. ``done`` (the episode
# terminator) is not in this template — the env appends it to its own help.
ACTION_HELP_TEMPLATE: str = (
    "  move_forward [N] — move N×{step}m forward (default 1). "
    "Blocked by walls / furniture (no-op).\n"
    "  turn_left        — rotate 90° counterclockwise.\n"
    "  turn_right       — rotate 90° clockwise.\n"
    "  turn_back        — rotate 180°."
)


@dataclass(frozen=True)
class PoseState(StateNode):
    """Per-env SE(2) pose on the walkable grid.

    ``(pos_ix, pos_iy)`` are integer cell indices in the variation's local
    walkable frame; ``yaw_idx`` is one of ``{0, 1, 2, 3}`` (East / N / W / S,
    matches :data:`FORWARD_DX` / :data:`FORWARD_DY`).

    Inherits default :meth:`StateNode.to_tensors` / :meth:`from_tensors` —
    all three fields are scalar ints so dtype inference yields ``long``.
    """

    pos_ix: int
    pos_iy: int
    yaw_idx: int
