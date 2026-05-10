"""Discrete rotation utilities for the Mental Rotation task.

All orientations and paths live on a grid defined by ``step_deg`` rotations
around fixed world-frame x, y, z axes.
"""

from __future__ import annotations

import math
from collections import deque

import torch
from isaaclab.utils.math import quat_error_magnitude, quat_from_angle_axis, quat_mul

from spatial_gym.core.utils.rotation import quat_normalize

from .constants import ROTATION_AXES

# Unit-step actions: each axis × {+1, -1}. Format matches the agent-facing
# convention ``{axis} {signed_int}`` (e.g. ``"yaw 1"``, ``"yaw -1"``)
# Order matters: the parallel arrays below index into the same row, used by BFS parent reconstruction.
ACTION_NAMES: list[str] = [f"{name} {s}" for name in ROTATION_AXES for s in (1, -1)]
_AXES = torch.tensor(
    [vec for vec in ROTATION_AXES.values() for _ in range(2)], dtype=torch.float32,
)
_SIGNS = torch.tensor([1.0, -1.0] * len(ROTATION_AXES), dtype=torch.float32)

# difficulty → (min_unit_steps, max_unit_steps)
DIFFICULTY_RANGES: dict[int, tuple[int, int]] = {
    1: (1, 3),
    2: (4, 6),
    3: (7, 10),
}


# -- Internal helpers --


def _deltas(step_deg: float, device: torch.device) -> torch.Tensor:
    """6 unit-step delta quaternions for ±x, ±y, ±z. Shape (6, 4)."""
    return quat_from_angle_axis(
        _SIGNS.to(device) * math.radians(step_deg), _AXES.to(device),
    )


def _quat_key(q: torch.Tensor) -> tuple[float, ...]:
    """Canonical rounded key for visited-set hashing (w ≥ 0)."""
    if q[0] < 0:
        q = -q
    return tuple(round(x.item(), 3) for x in q)


def _reconstruct(key: tuple, parent: dict[tuple, tuple | None]) -> list[str]:
    """Trace parent pointers back to start, return unit-step action list."""
    actions: list[str] = []
    k = key
    while parent[k] is not None:
        pk, ai = parent[k]
        actions.append(ACTION_NAMES[ai])
        k = pk
    actions.reverse()
    return actions


def _bfs(
    q_start: torch.Tensor,
    step_deg: float,
    max_steps: int,
    q_target: torch.Tensor | None = None,
) -> tuple[dict, dict, dict, tuple | None]:
    """Core BFS on the discrete rotation graph.

    Args:
        q_start: Origin quaternion ``(4,)`` wxyz.
        step_deg: Unit rotation in degrees.
        max_steps: Maximum depth.
        q_target: If given, return early when reached.

    Returns:
        ``(parent, quat_of, depth_of, found_key)``.
        *found_key* is set only when ``q_target`` is provided and found.
    """
    device = q_start.device
    threshold = math.radians(step_deg) * 0.1
    deltas = _deltas(step_deg, device)
    q_target_2d = q_target.unsqueeze(0) if q_target is not None else None

    sk = _quat_key(q_start)
    parent: dict[tuple, tuple | None] = {sk: None}
    quat_of: dict[tuple, torch.Tensor] = {sk: q_start}
    depth_of: dict[tuple, int] = {sk: 0}
    queue: deque[tuple] = deque([sk])

    while queue:
        ck = queue.popleft()
        if depth_of[ck] >= max_steps:
            continue
        cq = quat_of[ck]
        for i in range(6):
            nq = quat_normalize(quat_mul(deltas[i : i + 1], cq.unsqueeze(0))).squeeze(0)
            # Early exit for targeted search (before visited check)
            if q_target_2d is not None:
                if quat_error_magnitude(nq.unsqueeze(0), q_target_2d).item() < threshold:
                    nk = _quat_key(nq)
                    parent[nk] = (ck, i)
                    return parent, quat_of, depth_of, nk
            nk = _quat_key(nq)
            if nk in parent:
                continue
            parent[nk] = (ck, i)
            quat_of[nk] = nq
            depth_of[nk] = depth_of[ck] + 1
            queue.append(nk)

    return parent, quat_of, depth_of, None


# -- Public API --


def random_grid_quaternion(
    step_deg: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample random orientation on discrete grid (Rz · Ry · Rx, integer multiples of step_deg).

    Args:
        step_deg: Rotation step in degrees (must divide 360).
        device: Torch device.
        generator: Optional RNG.

    Returns:
        Quaternion ``(4,)`` wxyz.
    """
    n = round(360.0 / step_deg)
    rad = math.radians(step_deg)

    kx = torch.randint(0, n, (1,), device=device, generator=generator).float()
    ky = torch.randint(0, n, (1,), device=device, generator=generator).float()
    kz = torch.randint(0, n, (1,), device=device, generator=generator).float()

    qx = quat_from_angle_axis(kx * rad, torch.tensor([[1.0, 0, 0]], device=device))
    qy = quat_from_angle_axis(ky * rad, torch.tensor([[0, 1.0, 0]], device=device))
    qz = quat_from_angle_axis(kz * rad, torch.tensor([[0, 0, 1.0]], device=device))

    return quat_normalize(quat_mul(qz, quat_mul(qy, qx))).squeeze(0)


def build_reachable_map(
    q_start: torch.Tensor,
    step_deg: float,
    max_steps: int,
) -> dict[int, list[tuple[torch.Tensor, list[str]]]]:
    """BFS from ``q_start``: enumerate all reachable poses grouped by distance.

    Args:
        q_start: Origin quaternion ``(4,)`` wxyz.
        step_deg: Unit rotation in degrees.
        max_steps: Maximum BFS depth.

    Returns:
        ``{distance: [(quaternion, [unit_actions]), ...]}``.
        Actions are unit-step strings, e.g. ``["yaw 1", "yaw 1", "pitch -1"]``.
    """
    parent, quat_of, depth_of, _ = _bfs(q_start, step_deg, max_steps)

    start_key = _quat_key(q_start)
    result: dict[int, list[tuple[torch.Tensor, list[str]]]] = {}
    for key, d in depth_of.items():
        if key == start_key:
            continue
        result.setdefault(d, []).append((quat_of[key], _reconstruct(key, parent)))
    return result


def shortest_rotation_sequence(
    q_from: torch.Tensor,
    q_to: torch.Tensor,
    step_deg: float,
    max_depth: int = 20,
) -> list[str]:
    """Shortest unit-step rotation sequence between two orientations.

    Args:
        q_from: Start quaternion ``(4,)`` wxyz.
        q_to: Target quaternion ``(4,)`` wxyz.
        step_deg: Unit rotation in degrees.
        max_depth: Maximum search depth.

    Returns:
        Unit-step action list, e.g. ``["yaw 1", "yaw 1", "pitch -1"]``.
        Empty if already aligned or no path within ``max_depth``.
    """
    threshold = math.radians(step_deg) * 0.1
    if quat_error_magnitude(q_from.unsqueeze(0), q_to.unsqueeze(0)).item() < threshold:
        return []

    parent, _, _, found_key = _bfs(q_from, step_deg, max_depth, q_target=q_to)
    if found_key is None:
        return []
    return _reconstruct(found_key, parent)


