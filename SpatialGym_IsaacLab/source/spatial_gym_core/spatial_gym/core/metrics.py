"""Metrics — SGS score, epistemic ratio, and other evaluation metrics."""

from __future__ import annotations


def compute_sgs_score(trajectories: list[list[dict]]) -> float:
    """Compute Spatial Grounding Score across all envs.

    Args:
        trajectories: Per-env trajectory records.

    Returns:
        SGS score (0.0 to 1.0).
    """
    # TODO: implement SGS scoring logic
    if not trajectories:
        return 0.0
    total = sum(
        step["reward"] for traj in trajectories for step in traj
    )
    count = sum(len(traj) for traj in trajectories)
    return total / max(count, 1)


def compute_epistemic_ratio(trajectories: list[list[dict]]) -> float:
    """Compute epistemic ratio — fraction of information-gathering actions.

    Args:
        trajectories: Per-env trajectory records.

    Returns:
        Epistemic ratio (0.0 to 1.0).
    """
    # TODO: implement epistemic ratio logic
    return 0.0
