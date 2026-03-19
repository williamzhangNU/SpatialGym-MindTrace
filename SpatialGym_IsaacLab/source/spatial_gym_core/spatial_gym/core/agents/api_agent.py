"""APIAgent — parallel LLM calling with auto-resolved providers."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from isaaclab.utils import configclass

from .providers import Provider, build_provider
from .vlm_agent import Conversation

logger = logging.getLogger(__name__)


@configclass
class APIAgentCfg:
    """Configuration for APIAgent.

    Only ``model`` is required.  Provider, base URL, and API key are
    auto-resolved from the model name via environment variables.

    Reasoning / thinking fields are provider-specific:
      - ``reasoning_effort``: OpenAI o-series ("low" / "medium" / "high")
      - ``thinking_budget_tokens``: Anthropic extended thinking (0 = off)
    """

    model: str = "gpt-5-mini-2025-08-07"
    temperature: float = 1.0
    max_tokens: int = 1024 # Anthropic max_tokens / OpenAI max_completion_tokens
    max_workers: int = 16
    max_retries: int = 3
    retry_delay: float = 1.0
    # Reasoning / thinking budget
    reasoning_effort: str = "low"  # OpenAI
    thinking_budget_tokens: int = 512  # Anthropic extended thinking


class APIAgent:
    """VLM agent that queries LLM providers in parallel.

    Supports OpenAI, Anthropic, Gemini (OpenAI-compat), and OpenRouter
    (OpenAI-compat).  Provider is auto-resolved from ``cfg.model``.
    Implements the ``VLMAgent`` protocol.
    """

    def __init__(self, cfg: APIAgentCfg) -> None:
        self.cfg = cfg
        self._provider: Provider = build_provider(cfg)

    # -- internal ----------------------------------------------------------

    def _call_single(self, conversation: Conversation) -> str:
        """Call the provider for one conversation, with retry."""
        for attempt in range(self.cfg.max_retries):
            try:
                return self._provider(conversation)
            except Exception:
                if attempt == self.cfg.max_retries - 1:
                    raise
                wait = self.cfg.retry_delay * (2 ** attempt)
                logger.warning(
                    "Attempt %d/%d failed for %s, retrying in %.1fs...",
                    attempt + 1,
                    self.cfg.max_retries,
                    self.cfg.model,
                    wait,
                )
                time.sleep(wait)
        return ""  # unreachable — last attempt re-raises

    # -- public API --------------------------------------------------------

    def act(self, conversations: list[Conversation]) -> list[str]:
        """Send conversations to the provider in parallel.

        Args:
            conversations: One conversation per env.

        Returns:
            Order-preserving list of text action strings.
        """
        with ThreadPoolExecutor(max_workers=self.cfg.max_workers) as pool:
            return list(pool.map(self._call_single, conversations))


if __name__ == "__main__":
    import numpy as np
    from .vlm_agent import Message, MessageContent

    # agent = APIAgent(APIAgentCfg(model="gpt-5-mini-2025-08-07", max_tokens=512))
    agent = APIAgent(APIAgentCfg(model="claude-sonnet-4-5", max_tokens=512))

    colors = {
        "red":   np.full((64, 64, 3), [255,   0,   0], dtype=np.uint8),
        "green": np.full((64, 64, 3), [  0, 255,   0], dtype=np.uint8),
        "blue":  np.full((64, 64, 3), [  0,   0, 255], dtype=np.uint8),
        "white": np.full((64, 64, 3), [255, 255, 255], dtype=np.uint8),
    }
    convs = [
        [Message("user", [
            MessageContent("image", image=img),
            MessageContent("text", text=f"Reply with just '{i} <color>' where <color> is the image color."),
        ])]
        for i, img in enumerate(colors.values())
    ]
    print("=== Parallel + Image Color ===")
    for (name, _), reply in zip(colors.items(), agent.act(convs)):
        print(f"  expected={name:6s}  got={reply.strip()}")
