"""RandomProxyAgent — samples random actions via the VLM env, for debugging."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.utils import configclass

from .vlm_agent import Conversation

if TYPE_CHECKING:
    from ..vlm_env import BaseVLMEnv


@configclass
class RandomAgentCfg:
    """Configuration for RandomProxyAgent."""

    model: str = "random"
    seed: int = 42


class RandomProxyAgent:
    """Debug agent that delegates to vlm_env.sample_random_action().

    Implements VLMAgent protocol. No model inference — just random sampling.
    """

    def __init__(self, cfg: RandomAgentCfg, vlm_env: BaseVLMEnv) -> None:
        self.cfg = cfg
        self.vlm_env = vlm_env

    def act(self, conversations: list[Conversation]) -> list[str]:
        """Return a random action for each env.

        Args:
            conversations: Ignored; actions are sampled randomly.

        Returns:
            List of random text actions.
        """
        return [self.vlm_env.sample_random_action(i) for i in range(len(conversations))]
