"""Constants for the Camera Relocalization task."""

from __future__ import annotations

import math

# Difficulty -> D score range.
# D = path_length * (1 - weighted_coverage_auc) * (1 - weighted_relevance_auc)
DIFFICULTY_D_RANGES: dict[int, tuple[float, float]] = {
    1: (0.0, 5.0),    # Easy
    2: (5.0, 10.0),   # Medium
    3: (10.0, 50.0),  # Hard
}

# 4 cardinal yaw directions, 90-degree increments (East / North / West / South).
YAW_ANGLES = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]

# Forward (dx, dy) per yaw_idx: East=(+1,0), North=(0,+1), West=(-1,0), South=(0,-1).
FORWARD_DX = [1, 0, -1,  0]
FORWARD_DY = [0, 1,  0, -1]

# Action indices (must match CameraRelocalizationVLMEnvCfg.action_set order):
# ["noop", "move_forward", "turn_left", "turn_right", "turnaround", "done"]
FORWARD_IDX = 1
TURN_LEFT_IDX = 2
TURN_RIGHT_IDX = 3
TURNAROUND_IDX = 4
DONE_IDX = 5

# Yaw index delta for rotation actions (mod 4).
TURN_DELTA: dict[int, int] = {
    TURN_LEFT_IDX: 1,
    TURN_RIGHT_IDX: -1,
    TURNAROUND_IDX: 2,
}

# Direction index mapping for adjacency: East=0, North=1, West=2, South=3.
DIR_MAP: dict[tuple[int, int], int] = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}
