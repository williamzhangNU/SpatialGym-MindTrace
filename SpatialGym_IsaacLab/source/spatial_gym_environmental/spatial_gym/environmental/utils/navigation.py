"""Batched navigation primitives shared by environmental-scale tasks.

Tensor-batched forward kinematics + adjacency-tensor builder used inside
each task's ``step_states`` hot path. Scene-time loaders live in
:mod:`.scene`.

Public API:

- :func:`build_adjacency_tensor`: convert a variation's adjacency dict to a
  dense ``(W, H, 4)`` bool tensor.
- :func:`apply_forward_tensor`: tensor multi-step forward with all-or-nothing
  blocked-revert.
"""

from __future__ import annotations

import torch

from ..constants import FORWARD_DX, FORWARD_DY
from .scene import WalkableData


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
    *,
    check_goal: bool = False,
    goal_pos: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tensor-batched multi-step forward with all-or-nothing blocked-revert.

    For each move env, advance ``multiplier`` 2-cell steps along its yaw,
    checking 2-edge adjacency per step (cur→mid→end). If any step is
    blocked, revert position and flag the env. Non-move envs are untouched.

    When ``check_goal=True`` (NPD), each sub-cell (mid and end) is checked
    against ``goal_pos`` per step; on first hit the step partial-executes
    (pos stops at mid or end) and the env is flagged ``goal_entered`` so
    the remaining ``multiplier > s`` iterations are skipped. Goal entry
    partial-walk is asymmetric with blocked-revert (blocked rolls back
    everything; goal-entry preserves walked progress).

    Args:
        pos_idx: ``(N, 2)`` long, per-env grid position.
        yaw_idx: ``(N,)`` long, per-env yaw 0–3 (East/N/W/S, matches
            :data:`FORWARD_DX` / :data:`FORWARD_DY`).
        multiplier: ``(N,)`` long, unsigned forward step count.
        is_move: ``(N,)`` bool — only these envs attempt to move.
        variation_ids: ``(N,)`` long, index into ``adj_t_stack``.
        adj_t_stack: ``(V, max_W, max_H, 4)`` bool, padded adjacency.
        adj_offsets: ``(V, 2)`` long, local coords ``= pos - offset``.
        check_goal: When ``True``, terminate the per-env loop on goal
            entry and report partial walked count. Default ``False``
            preserves the pure all-or-nothing behaviour CR relies on.
        goal_pos: ``(N, 2)`` long, per-env goal cell ``(ix, iy)``.
            Required when ``check_goal=True``; ignored otherwise.

    Returns:
        ``(new_pos, blocked, goal_entered, walked_cells)``:

        - ``new_pos``: ``(N, 2)`` long — pos after this action (reverted for
          blocked envs; partial for goal-entered envs).
        - ``blocked``: ``(N,)`` bool — env hit an impassable edge.
        - ``goal_entered``: ``(N,)`` bool — env reached goal during this
          action. Always all-False when ``check_goal=False``.
        - ``walked_cells``: ``(N,)`` long — completed step count for this
          action. Each successful step (full advance OR goal-stop) adds 1;
          blocked envs reset to 0 (consistent with all-or-nothing revert).
    """
    n = pos_idx.shape[0]
    device = pos_idx.device

    if check_goal:
        if goal_pos is None:
            raise ValueError(
                "apply_forward_tensor: goal_pos required when check_goal=True",
            )
        if goal_pos.shape != (n, 2):
            raise ValueError(
                f"goal_pos shape {tuple(goal_pos.shape)} != ({n}, 2)",
            )

    orig_pos = pos_idx.clone()
    blocked = torch.zeros(n, dtype=torch.bool, device=device)
    goal_entered = torch.zeros(n, dtype=torch.bool, device=device)
    walked_cells = torch.zeros(n, dtype=torch.long, device=device)
    pos = pos_idx.clone()

    if not is_move.any():
        return pos, blocked, goal_entered, walked_cells

    forward_dx_t = torch.tensor(FORWARD_DX, dtype=torch.long, device=device)
    forward_dy_t = torch.tensor(FORWARD_DY, dtype=torch.long, device=device)
    delta = torch.stack([forward_dx_t[yaw_idx], forward_dy_t[yaw_idx]], dim=-1)

    # adj_t_stack's last dim and yaw_idx share E/N/W/S order — index = heading.
    offsets = adj_offsets[variation_ids]  # (n, 2)
    max_W = adj_t_stack.shape[1]
    max_H = adj_t_stack.shape[2]

    max_steps = int(multiplier.max().item())
    for s in range(max_steps):
        active = is_move & (multiplier > s) & ~blocked & ~goal_entered
        if not active.any():
            break

        # cur check: defensive — if pos already == goal_pos at the start of a
        # sub-step (init==goal slipped past preprocess, or external caller
        # state), latch goal_entered and skip the rest. The active-mask short-
        # circuit normally prevents this from firing on step s>0.
        if check_goal:
            cur_at_goal = (pos == goal_pos).all(dim=-1) & active
            goal_entered = goal_entered | cur_at_goal
            active = active & ~cur_at_goal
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

        cur_lx = cur_local[:, 0].clamp(0, max_W - 1)
        cur_ly = cur_local[:, 1].clamp(0, max_H - 1)
        mid_lx = mid_local[:, 0].clamp(0, max_W - 1)
        mid_ly = mid_local[:, 1].clamp(0, max_H - 1)

        cur_pass = adj_t_stack[variation_ids, cur_lx, cur_ly, yaw_idx]
        mid_pass = adj_t_stack[variation_ids, mid_lx, mid_ly, yaw_idx]

        # ``end`` bounds aren't checked: the adjacency dict only carries walkable
        # cells, and the bbox is derived from those cells, so ``mid_pass=True``
        # ⟹ ``end`` is walkable ⟹ ``end`` is in bbox by construction.
        can_reach_mid = active & cur_in & mid_in & cur_pass
        can_advance = can_reach_mid & mid_pass

        if check_goal:
            # mid wins: if goal == mid, stop at mid even when end is also passable.
            mid_at_goal = (mid == goal_pos).all(dim=-1) & can_reach_mid
            end_at_goal = (end == goal_pos).all(dim=-1) & can_advance & ~mid_at_goal
            new_goal = mid_at_goal | end_at_goal

            normal_advance = can_advance & ~new_goal
            pos = torch.where(mid_at_goal.unsqueeze(-1), mid, pos)
            pos = torch.where(end_at_goal.unsqueeze(-1), end, pos)
            pos = torch.where(normal_advance.unsqueeze(-1), end, pos)

            goal_entered = goal_entered | new_goal
            walked_cells = walked_cells + (normal_advance | new_goal).long()
            # Block when no advance AND no mid-goal stop (mid-goal salvages the step).
            will_block = active & ~can_advance & ~mid_at_goal
        else:
            pos = torch.where(can_advance.unsqueeze(-1), end, pos)
            walked_cells = walked_cells + can_advance.long()
            will_block = active & ~can_advance

        blocked = blocked | will_block

    # All-or-nothing for blocked: revert pos and walked. Goal-entered envs were
    # excluded from the active mask after their goal step, so blocked &
    # goal_entered = empty by construction.
    pos = torch.where(blocked.unsqueeze(-1), orig_pos, pos)
    walked_cells = torch.where(blocked, torch.zeros_like(walked_cells), walked_cells)

    return pos, blocked & is_move, goal_entered, walked_cells
