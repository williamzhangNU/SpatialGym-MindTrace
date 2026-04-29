"""Runtime navigation helpers for Camera Relocalization.

Per-step / per-episode-event helpers used inside the env's hot path:
pair sampling, FOV-IOU lookup, and tensor-batched forward kinematics.
Scene-time data structures, JSON loaders, and lighting config live in
:mod:`scene_utils`.

Public API:

- ``sample_pair_in_range``: sample one (init, goal) pair within a difficulty
  bracket; raises if the bracket is empty (no silent fallback).
- ``compute_fov_iou``: thin wrapper around :meth:`VisibilityData.weighted_iou`
  used at episode end.
- ``build_adjacency_tensor``: convert a variation's adjacency dict to a
  dense ``(W, H, 4)`` bool tensor for batched gather. Called once per
  variation at env init.
- ``apply_forward_tensor``: tensor multi-step forward with all-or-nothing
  blocked-revert. Equivalent to the original per-env Python loop, applied
  in parallel across all envs.
"""

from __future__ import annotations

import torch

from .scene_utils import VisibilityData, WalkableData


# -- Pair sampling -------------------------------------------------------------

def sample_pair_in_range(
    pairs: list[dict],
    d_min: float,
    d_max: float,
    generator: torch.Generator,
    device: torch.device,
) -> dict:
    """Sample one (init, goal) pair with difficulty in ``[d_min, d_max)``.

    Half-open bracket matches ``DIFFICULTY_D_RANGES`` and the
    ``count_d{N}`` partitioning in ``precompute_difficulty.py`` so a pair
    at exactly ``d_max`` (e.g. ``d=2.0``) is counted in only one tier.

    Args:
        pairs: Precomputed pairs from ``WalkableData.pairs``.
        d_min: Inclusive lower difficulty bound.
        d_max: Exclusive upper difficulty bound.
        generator: Per-env :class:`torch.Generator` for reproducibility.
        device: Torch device for sampling.

    Returns:
        One pair dict (with ``goal``, ``init``, ``d``, ``len``, ``turns``).

    Raises:
        RuntimeError: If ``pairs`` is empty or no pair lies in
            ``[d_min, d_max)`` (the env precheck guarantees this only
            happens when the manifest's ``difficulty_counts`` is stale).
    """
    if not pairs:
        raise RuntimeError(
            "No precomputed pairs available. "
            "Run assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh"
        )
    matching = [p for p in pairs if d_min <= p["d"] < d_max]
    if not matching:
        raise RuntimeError(
            f"No pairs in difficulty range [{d_min}, {d_max}). "
            f"Manifest 'difficulty_counts' may be stale — regenerate with "
            f"generate_camera_reloc_manifest.py."
        )
    pi = int(torch.randint(
        0, len(matching), (1,), device=device, generator=generator,
    ).item())
    return matching[pi]


# -- FOV-IOU lookup ------------------------------------------------------------

def compute_fov_iou(
    vis: VisibilityData,
    goal_state: tuple[int, int, int],
    final_state: tuple[int, int, int],
) -> float:
    """Compute weighted-FOV IOU between final and goal states.

    Thin wrapper around :meth:`VisibilityData.weighted_iou`. Lives here
    instead of in the env class because the underlying lookup is pure
    data — env.py should only host base-class hooks.
    """
    return vis.weighted_iou(goal_state, final_state)


# -- Tensor-batched forward kinematics -----------------------------------------

def build_adjacency_tensor(
    walkable_data: WalkableData,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Convert a variation's adjacency dict to a dense ``(W, H, 4)`` bool tensor.

    Used by :func:`apply_forward_tensor` for batched gather. Cells absent
    from ``walkable_data.adjacency`` are filled with ``False`` (= blocked
    in every direction), so out-of-bounds lookups during forward stepping
    return ``False`` and abort the move.

    Args:
        walkable_data: Source data; ``adjacency`` keys are ``(ix, iy)``,
            values are ``[east, north, west, south]`` bool/int lists.
        device: Torch device for the output tensor.

    Returns:
        ``(adj_tensor, offset)`` where ``adj_tensor`` has shape
        ``(W, H, 4)`` (``W = max_x - min_x + 1``, similarly for ``H``)
        and ``offset = (min_x, min_y)`` lets callers convert world-frame
        cell coords to local indices via ``local = world - offset``.
        For an empty adjacency (no cells), returns a ``(1, 1, 4)`` zeros
        tensor with offset ``(0, 0)``.
    """
    if not walkable_data.adjacency:
        return torch.zeros((1, 1, 4), dtype=torch.bool, device=device), (0, 0)

    keys = list(walkable_data.adjacency.keys())
    min_x = min(k[0] for k in keys)
    min_y = min(k[1] for k in keys)
    max_x = max(k[0] for k in keys)
    max_y = max(k[1] for k in keys)
    W = max_x - min_x + 1
    H = max_y - min_y + 1

    adj_t = torch.zeros((W, H, 4), dtype=torch.bool, device=device)
    for (ix, iy), mask in walkable_data.adjacency.items():
        adj_t[ix - min_x, iy - min_y] = torch.tensor(
            [bool(m) for m in mask], dtype=torch.bool, device=device,
        )
    return adj_t, (min_x, min_y)


def apply_forward_tensor(
    pos_idx: torch.Tensor,
    yaw_idx: torch.Tensor,
    multiplier: torch.Tensor,
    is_move: torch.Tensor,
    variation_ids: torch.Tensor,
    adj_t_stack: torch.Tensor,
    adj_offsets: torch.Tensor,
    forward_dx_t: torch.Tensor,
    forward_dy_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tensor-batched multi-step forward with all-or-nothing blocked-revert.

    Equivalent to the original per-env Python loop ``_apply_forward``: for
    each move env, advance ``multiplier`` cells along its yaw, checking
    2-edge adjacency at each step (cur→mid→end). If any step is blocked,
    revert that env's position to the pre-move snapshot and flag it as
    blocked. Non-move envs are untouched.

    The step loop is a Python ``for`` — each step depends on the previous
    one — but every step's adjacency lookup, mask combine, and position
    update is fully vectorized via batched tensor indexing.

    Args:
        pos_idx: Per-env grid position, shape ``(N, 2)`` long.
        yaw_idx: Per-env yaw index 0–3, shape ``(N,)`` long.
        multiplier: Per-env unsigned move count, shape ``(N,)`` long.
        is_move: Per-env boolean — only these envs attempt to move.
        variation_ids: Per-env variation index into ``adj_t_stack``,
            shape ``(N,)`` long.
        adj_t_stack: Padded adjacency stack, shape ``(V, max_W, max_H, 4)``
            bool. Out-of-variation cells must be ``False``.
        adj_offsets: Per-variation offset, shape ``(V, 2)`` long. Local
            coords ``= pos - adj_offsets[variation]``.
        forward_dx_t: ``[1, 0, -1, 0]`` long tensor (East/N/W/S).
        forward_dy_t: ``[0, 1, 0, -1]`` long tensor.

    Returns:
        ``(new_pos, blocked)`` — ``new_pos`` is ``pos_idx`` shape with
        successful moves applied; blocked envs' positions are reverted to
        the input. ``blocked`` is a bool mask, ``True`` only for move envs
        whose intended path was obstructed (matches the original
        ``self._move_blocked[i] = True`` semantics).
    """
    n = pos_idx.shape[0]
    device = pos_idx.device

    orig_pos = pos_idx.clone()
    blocked = torch.zeros(n, dtype=torch.bool, device=device)
    pos = pos_idx.clone()

    if not is_move.any():
        return pos, blocked

    dx = forward_dx_t[yaw_idx]
    dy = forward_dy_t[yaw_idx]
    delta = torch.stack([dx, dy], dim=-1)
    d_idx = yaw_idx  # DIR_MAP order matches yaw_idx (East=0, North=1, West=2, South=3)

    offsets = adj_offsets[variation_ids]  # (n, 2)
    max_W = adj_t_stack.shape[1]
    max_H = adj_t_stack.shape[2]

    max_steps = int(multiplier.max().item())
    for s in range(max_steps):
        active = is_move & (multiplier > s) & ~blocked
        if not active.any():
            break

        cur_local = pos - offsets
        mid = pos + delta
        mid_local = mid - offsets
        end = mid + delta

        cur_in = (
            (cur_local[:, 0] >= 0) & (cur_local[:, 0] < max_W)
            & (cur_local[:, 1] >= 0) & (cur_local[:, 1] < max_H)
        )
        mid_in = (
            (mid_local[:, 0] >= 0) & (mid_local[:, 0] < max_W)
            & (mid_local[:, 1] >= 0) & (mid_local[:, 1] < max_H)
        )
        in_bounds = cur_in & mid_in

        cur_lx = cur_local[:, 0].clamp(0, max_W - 1)
        cur_ly = cur_local[:, 1].clamp(0, max_H - 1)
        mid_lx = mid_local[:, 0].clamp(0, max_W - 1)
        mid_ly = mid_local[:, 1].clamp(0, max_H - 1)

        cur_pass = adj_t_stack[variation_ids, cur_lx, cur_ly, d_idx]
        mid_pass = adj_t_stack[variation_ids, mid_lx, mid_ly, d_idx]

        can_advance = active & in_bounds & cur_pass & mid_pass
        will_block = active & ~can_advance

        pos = torch.where(can_advance.unsqueeze(-1), end, pos)
        blocked = blocked | will_block

    # All-or-nothing: revert blocked envs' positions to the pre-move snapshot.
    pos = torch.where(blocked.unsqueeze(-1), orig_pos, pos)
    # Only move envs can be blocked; non-move envs always have blocked=False.
    return pos, blocked & is_move
