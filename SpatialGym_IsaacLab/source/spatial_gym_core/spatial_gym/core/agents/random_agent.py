"""RandomProxyAgent — samples random actions via the VLM env, for debugging."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from isaaclab.utils import configclass

from ..utils.seed import derive_seed
from .vlm_agent import Conversation

if TYPE_CHECKING:
    from ..vlm_env import BaseVLMEnv


@configclass
class RandomAgentCfg:
    """Configuration for RandomProxyAgent."""

    model: str = "random"
    seed: int = 42


class RandomProxyAgent:
    """Debug agent that delegates to ``vlm_env.sample_random_action()``.

    Owns one ``random.Random`` per env, derived from ``cfg.seed`` and ``env_idx``
    so that all K×B envs produce independent action streams.
    """

    def __init__(self, cfg: RandomAgentCfg, vlm_env: BaseVLMEnv) -> None:
        self.cfg = cfg
        self.vlm_env = vlm_env
        self._rngs = [
            random.Random(derive_seed(cfg.seed, "random_agent", i))
            for i in range(vlm_env.num_envs)
        ]

    def act(self, conversations: list[Conversation]) -> list[str]:
        """Return a random action per env using this agent's per-env RNGs."""
        return [
            self.vlm_env.sample_random_action(i, self._rngs[i])
            for i in range(len(conversations))
        ]
