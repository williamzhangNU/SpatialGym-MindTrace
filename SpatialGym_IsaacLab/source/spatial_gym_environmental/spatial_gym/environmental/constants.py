"""Shared constants for environmental-scale (grid + 4-yaw) navigation tasks.

Holds primitives reused across :mod:`camera_relocalization` and
:mod:`novel_path_discovery`: SE(2) pose state, yaw / forward-delta tables,
and the 4-action help template. Task-specific constants (``ACTIONS``,
``ACT_IDX``, ``ACTION_RE``, difficulty thresholds) live in each task's
own ``constants.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from spatial_gym.core import StateNode


# 4 cardinal yaw directions, 90-degree increments (East / North / West / South).
YAW_ANGLES: list[float] = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]

# Forward (dx, dy) per yaw_idx: East=(+1,0), North=(0,+1), West=(-1,0), South=(0,-1).
FORWARD_DX: list[int] = [1, 0, -1, 0]
FORWARD_DY: list[int] = [0, 1, 0, -1]

# One ``move_forward`` action covers ``move_step / grid_step =
# 0.5 / 0.25 = 2`` walkable cells. ``apply_forward_tensor`` encodes this
# implicitly via ``mid = pos + delta; end = mid + delta`` (delta = unit step
# along yaw, two applications = 2-cell move). Preprocess scripts under
# ``assets/utils/generators/environmental/`` hard-code the literal ``2``
# because they run as standalone Python (no isaaclab dependency, can't import
# from this module) — any change here must be mirrored there (search ``2 *
# FORWARD_DX``, ``abs(...) == 2``).
FORWARD_STEP_CELLS: int = 2


# Shared action help; consumer fills ``{step}``. Task-specific terminators
# (e.g. CR's ``done``) are appended by each task's own template.
ACTION_HELP_TEMPLATE: str = (
    "  move_forward [N] — move N×{step}m forward (default 1). "
    "Blocked by walls / furniture (no-op).\n"
    "  turn_left        — rotate 90° counterclockwise.\n"
    "  turn_right       — rotate 90° clockwise.\n"
    "  turn_back        — rotate 180°."
)


@dataclass(frozen=True)
class PoseState(StateNode):
    """Per-env SE(2) pose on a walkable grid.

    ``(pos_ix, pos_iy)`` are integer cell indices in the variation's local
    walkable frame; ``yaw_idx`` is one of ``{0, 1, 2, 3}`` (East / N / W / S,
    matches :data:`FORWARD_DX` / :data:`FORWARD_DY`).

    Inherits default :meth:`StateNode.to_tensors` / :meth:`from_tensors` —
    all three fields are scalar ints so dtype inference yields ``long``.
    """

    pos_ix: int
    pos_iy: int
    yaw_idx: int
