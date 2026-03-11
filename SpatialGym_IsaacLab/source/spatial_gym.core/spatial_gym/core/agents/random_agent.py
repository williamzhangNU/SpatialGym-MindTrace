"""RandomProxyAgent — samples random actions via the wrapper, for debugging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .protocol import Conversation

if TYPE_CHECKING:
    from ..wrapper import BaseVLMWrapper


@dataclass
class RandomAgentCfg:
    """Configuration for RandomProxyAgent."""

    seed: int = 42


class RandomProxyAgent:
    """Debug agent that delegates to wrapper.sample_random_action()."""

    def __init__(self, cfg: RandomAgentCfg, wrapper: BaseVLMWrapper) -> None:
        self.cfg = cfg
        self.wrapper = wrapper

    def act(self, conversations: list[Conversation]) -> list[str]:
        """Return a random action for each env.

        Args:
            conversations: Ignored; actions are sampled randomly.

        Returns:
            List of random text actions.
        """
        return [self.wrapper.sample_random_action(i) for i in range(len(conversations))]
