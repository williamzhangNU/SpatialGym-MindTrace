"""Metrics — average reward, success rate, and other evaluation metrics."""

from __future__ import annotations


def compute_avg_reward(trajectories: list[list[dict]]) -> float:
    """Compute average per-step reward across all envs.

    Args:
        trajectories: Per-env trajectory records (list of turn dicts).

    Returns:
        Average reward per step (0.0 if no steps).
    """
    if not trajectories:
        return 0.0
    total = sum(
        step["reward"] for traj in trajectories for step in traj
    )
    count = sum(len(traj) for traj in trajectories)
    return total / max(count, 1)


def compute_success_rate(trajectories: list[list[dict]]) -> float:
    """Compute fraction of envs that terminated with positive total reward.

    Args:
        trajectories: Per-env trajectory records (list of turn dicts).

    Returns:
        Success rate (0.0 to 1.0).
    """
    if not trajectories:
        return 0.0
    successes = 0
    for traj in trajectories:
        if not traj:
            continue
        total_reward = sum(step["reward"] for step in traj)
        if traj[-1].get("terminated", False) and total_reward > 0:
            successes += 1
    return successes / len(trajectories)
