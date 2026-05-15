"""MC question payload — one per env per reset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..base import ActionPath, StateNode


@dataclass
class MCQuestion:
    """Multiple-choice question payload (one per env per reset).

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
