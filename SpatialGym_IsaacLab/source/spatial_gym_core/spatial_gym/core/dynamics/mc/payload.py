"""MC question payloads — one per env per reset, for both FD and ID forms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..base import ActionPath, StateNode


@dataclass
class ForwardMCQuestion:
    """Forward-MC question payload (one per env per reset).

    Attributes:
        initial_image: Pre-action scene image ``(H, W, 3)`` uint8.
        action: The action path applied between initial and ground-truth states
            (length 1 for single-step episodes, > 1 for multi-step).
        candidate_images: ``1 + num_distractors`` images, post-shuffle order.
        candidate_states: State nodes parallel to ``candidate_images``.
        correct_index: Ground-truth index in the shuffled list.
        valid: ``False`` if the env terminated mid-path while walking the GT
            sequence — metrics drop these envs entirely. Default ``True``.
    """

    initial_image: np.ndarray
    action: ActionPath
    candidate_images: list[np.ndarray]
    candidate_states: list[StateNode]
    correct_index: int
    valid: bool = True


@dataclass
class InverseMCQuestion:
    """Inverse-MC question payload (one per env per reset).

    Attributes:
        initial_image: Pre-action scene image ``(H, W, 3)`` uint8.
        final_image: Post-rollout scene image ``(H, W, 3)`` uint8.
        candidate_paths: ``1 + num_distractors`` action paths, post-shuffle order.
        candidate_end_states: End states reached by each candidate path
            (parallel to ``candidate_paths``), used for downstream auditing.
        correct_index: Ground-truth index in the shuffled list.
        valid: ``False`` if GT rollout failed OR distractor sampling did not
            converge to ``num_distractors`` collision-free candidates. Metrics
            drop these envs.
    """

    initial_image: np.ndarray
    final_image: np.ndarray
    candidate_paths: list[ActionPath]
    candidate_end_states: list[StateNode]
    correct_index: int
    valid: bool = True
