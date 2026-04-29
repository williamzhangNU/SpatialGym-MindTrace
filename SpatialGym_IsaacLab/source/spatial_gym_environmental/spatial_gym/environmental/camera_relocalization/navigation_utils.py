"""Runtime navigation helpers for Camera Relocalization.

Per-step / per-episode-event helpers used inside the env's hot path:
pair sampling and tensor-batched forward kinematics. Scene-time loaders
and lighting config live in :mod:`scene_utils`.

Public API:

- ``sample_pair_in_range``: sample one (init, goal) pair within a difficulty
  bracket.
- ``build_adjacency_tensor``: convert a variation's adjacency dict to a
  dense ``(W, H, 4)`` bool tensor.
- ``apply_forward_tensor``: tensor multi-step forward with all-or-nothing
  blocked-revert.
"""

from __future__ import annotations

import torch

from .constants import FORWARD_DX, FORWARD_DY
from .scene_utils import WalkableData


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
        raise RuntimeError("No precomputed pairs available.")
    matching = [p for p in pairs if d_min <= p["d"] < d_max]
    if not matching:
        raise RuntimeError(f"No pairs in difficulty range [{d_min}, {d_max}).")
    pi = int(torch.randint(
        0, len(matching), (1,), device=device, generator=generator,
    ).item())
    return matching[pi]


# -- Tensor-batched forward kinematics -----------------------------------------

def build_adjacency_tensor(
    walkable_data: WalkableData,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Convert adjacency dict to dense ``(W, H, 4)`` bool tensor + offset.

    Last-dim order matches ``FORWARD_DX/DY`` (East/N/W/S). Cells absent
    from the dict are ``False`` in every direction, so out-of-bounds
    lookups during stepping safely abort the move. World-frame coords
    map to local via ``local = world - offset``. Empty adjacency → ``(1,1,4)``
    zeros, offset ``(0,0)``.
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tensor-batched multi-step forward with all-or-nothing blocked-revert.

    For each move env, advance ``multiplier`` cells along its yaw, checking
    2-edge adjacency at each step (cur→mid→end). If any step is blocked,
    revert position and flag the env. Non-move envs are untouched.

    Args:
        pos_idx: ``(N, 2)`` long, per-env grid position.
        yaw_idx: ``(N,)`` long, per-env yaw 0–3 (East/N/W/S, matches
            :data:`FORWARD_DX` / :data:`FORWARD_DY`).
        multiplier: ``(N,)`` long, unsigned forward step count.
        is_move: ``(N,)`` bool — only these envs attempt to move.
        variation_ids: ``(N,)`` long, index into ``adj_t_stack``.
        adj_t_stack: ``(V, max_W, max_H, 4)`` bool, padded adjacency.
        adj_offsets: ``(V, 2)`` long, local coords ``= pos - offset``.

    Returns:
        ``(new_pos, blocked)`` — blocked envs revert to input ``pos_idx``.
    """
    n = pos_idx.shape[0]
    device = pos_idx.device

    orig_pos = pos_idx.clone()
    blocked = torch.zeros(n, dtype=torch.bool, device=device)
    pos = pos_idx.clone()

    if not is_move.any():
        return pos, blocked

    forward_dx_t = torch.tensor(FORWARD_DX, dtype=torch.long, device=device)
    forward_dy_t = torch.tensor(FORWARD_DY, dtype=torch.long, device=device)
    dx = forward_dx_t[yaw_idx]
    dy = forward_dy_t[yaw_idx]
    delta = torch.stack([dx, dy], dim=-1)
    # adj_t_stack's last dim (4) and yaw_idx share order East=0/N=1/W=2/S=3,
    # so querying adj_t_stack[..., yaw_idx] returns "can advance along heading".
    d_idx = yaw_idx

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
