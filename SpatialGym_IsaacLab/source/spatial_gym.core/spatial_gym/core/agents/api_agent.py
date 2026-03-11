"""APIAgent — calls an OpenAI-compatible API for VLM decisions."""

from __future__ import annotations

from dataclasses import dataclass

from .vlm_agent import Conversation


@dataclass
class APIAgentCfg:
    """Configuration for APIAgent."""

    base_url: str = "http://localhost:8000/v1"
    model: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 256
    api_key: str = ""


class APIAgent:
    """VLM agent that queries an OpenAI-compatible chat API.

    Implements VLMAgent protocol. Must implement:
        act(): convert Conversation to ChatML, call API, return text actions.
    """

    def __init__(self, cfg: APIAgentCfg) -> None:
        self.cfg = cfg

    def act(self, conversations: list[Conversation]) -> list[str]:
        """Send conversations to API and return text actions.

        Args:
            conversations: One conversation per env.

        Returns:
            List of text action strings.

        Raises:
            NotImplementedError: API integration not yet implemented.
        """
        # TODO: implement OpenAI-compatible API calls with async batching
        raise NotImplementedError("APIAgent.act() not yet implemented")
