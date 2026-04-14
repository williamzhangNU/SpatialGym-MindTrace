"""Camera Relocalization task — task-specific constants."""

from __future__ import annotations

# ── Difficulty → D score range ─────────────────────────────────────────────────
# D = path_length × (1 - weighted_coverage_auc) × (1 - weighted_relevance_auc)
_DIFFICULTY_D_RANGES: dict[int, tuple[float, float]] = {
    1: (0.0, 5.0),    # Easy
    2: (5.0, 10.0),   # Medium
    3: (10.0, 50.0),  # Hard
}

# ── Navigation geometry ────────────────────────────────────────────────────────
# 4 cardinal yaw directions, 90° increments (East / North / West / South)
_YAW_ANGLES = [0.0, 1.5707963, 3.1415927, 4.7123890]  # 0, π/2, π, 3π/2

# Forward (dx, dy) per yaw_idx: East=(+1,0) North=(0,+1) West=(-1,0) South=(0,-1)
_FORWARD_DX = [1, 0, -1,  0]
_FORWARD_DY = [0, 1,  0, -1]

# ── Action indices (must match CameraRelocVLMEnvCfg.action_set order) ─────────
_FORWARD = 1
_TURN_LEFT = 2
_TURN_RIGHT = 3
_TURNAROUND = 4
_SUBMIT = 5

# Yaw index delta for rotation actions (mod 4)
_TURN_DELTA: dict[int, int] = {_TURN_LEFT: 1, _TURN_RIGHT: -1, _TURNAROUND: 2}

# Direction index mapping for adjacency: East=0, North=1, West=2, South=3
_DIR_MAP: dict[tuple[int, int], int] = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}
