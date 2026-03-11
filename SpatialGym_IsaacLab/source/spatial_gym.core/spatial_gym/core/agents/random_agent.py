"""RandomProxyAgent — samples random actions via the env wrapper, for debugging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .vlm_agent import Conversation

if TYPE_CHECKING:
    from ..wrapper import BaseVLMEnvWrapper


@dataclass
class RandomAgentCfg:
    """Configuration for RandomProxyAgent."""

    seed: int = 42


class RandomProxyAgent:
    """Debug agent that delegates to env_wrapper.sample_random_action().

    Implements VLMAgent protocol. No model inference — just random sampling.
    """

    def __init__(self, cfg: RandomAgentCfg, env_wrapper: BaseVLMEnvWrapper) -> None:
        self.cfg = cfg
        self.env_wrapper = env_wrapper

    def act(self, conversations: list[Conversation]) -> list[str]:
        """Return a random action for each env.

        Args:
            conversations: Ignored; actions are sampled randomly.

        Returns:
            List of random text actions.
        """
        return [self.env_wrapper.sample_random_action(i) for i in range(len(conversations))]
