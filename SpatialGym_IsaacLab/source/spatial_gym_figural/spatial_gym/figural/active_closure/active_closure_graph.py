"""``BaseTaskGraph`` adapter for the Active Closure task.

State node = ``(current_view, visible_count)``. With deterministic reveal
ordering on the env side, the pair fully determines the rendered image.

Edges are restricted to ``reveal`` only: each step advances the visibility
pointer by the env's per-action chunk. View is sampled at distractor time
only (it varies across distractors but is not advanced here).

TODO: extend the action vocabulary to include ``view N`` once the question
template can distinguish "after K reveals at view V" from a purely reveal-
driven trajectory. ``done LETTER`` stays excluded — it's the episode terminator.
"""

from __future__ import annotations

import random

from spatial_gym.core.dynamics import ActionEdge, BaseTaskGraph

from .active_closure_env import ActiveClosureEnv
from .constants import ACT_IDX, ACTION_HELP_FORWARD, NUM_VIEWPOINTS, ViewState


class ActiveClosureGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`ActiveClosureEnv`."""

    action_help: str = ACTION_HELP_FORWARD

    def sample_action(self, env_idx: int, rng: random.Random) -> ActionEdge:
        """Always emit ``reveal`` — "what does the object look like after K reveals?"."""
        del env_idx, rng
        return ActionEdge(name="reveal", tensor=(float(ACT_IDX["reveal"]), 0.0))

    def sample_state(self, env_idx: int, rng: random.Random) -> ViewState:
        """Random ``(view, visible_count)`` within ``[initial_visible, num_voxels]``."""
        env: ActiveClosureEnv = self.env  # type: ignore[assignment]
        lo, hi = env.initial_visible_count(env_idx), env._num_voxels[env_idx]
        return ViewState(
            current_view=rng.randrange(NUM_VIEWPOINTS),
            visible_count=rng.randint(lo, hi) if hi > lo else lo,
        )
