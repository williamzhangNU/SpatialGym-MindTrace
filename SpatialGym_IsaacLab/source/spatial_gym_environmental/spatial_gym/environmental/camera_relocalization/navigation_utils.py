"""Pair sampling for Camera Relocalization (task-specific).

Tensor-batched forward kinematics + adjacency builder live in
:mod:`spatial_gym.environmental.utils.navigation`.
"""

from __future__ import annotations

import torch


def sample_pair_for_tier(
    pairs: list[dict],
    tier: int,
    generator: torch.Generator,
    device: torch.device,
) -> dict:
    """Sample one (init, goal) pair tagged with ``tier``.

    Joint (D-score, path-length) filter is applied in preprocess
    (``precompute_cr_difficulty.py::_assign_tier``); pairs carry a ``tier``
    field, so this is a simple equality filter.

    Args:
        pairs: Precomputed pairs from ``WalkableData.pairs``.
        tier: Difficulty tier (1, 2, or 3).
        generator: Per-env :class:`torch.Generator` for reproducibility.
        device: Torch device for sampling.

    Returns:
        One pair dict with keys ``goal``, ``init``, ``L_opt``, ``d_score``,
        ``fov_iou``, ``tier``.

    Raises:
        RuntimeError: ``pairs`` empty or no pair has ``tier`` (env precheck
            guarantees this only happens with a stale manifest).
    """
    if not pairs:
        raise RuntimeError("No precomputed pairs available.")
    matching = [p for p in pairs if p["tier"] == tier]
    if not matching:
        raise RuntimeError(f"No pairs for difficulty tier {tier}.")
    pi = int(torch.randint(
        0, len(matching), (1,), device=device, generator=generator,
    ).item())
    return matching[pi]
