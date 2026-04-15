"""LLM provider registry — maps model names to callable providers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..api_agent import APIAgentCfg
    from ..vlm_agent import Conversation


class Provider(Protocol):
    """A configured LLM provider. Stateless per-call — just send a conversation."""

    def __call__(self, conversation: Conversation) -> str: ...


# ---------------------------------------------------------------------------
# Provider info & registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderInfo:
    """Metadata for routing a model name to the right SDK and endpoint."""

    sdk: str  # "openai" | "anthropic"
    base_url: str | None = None
    api_key_env: str = ""


# Model-name prefix → provider info.  Longest prefix wins.
_REGISTRY: dict[str, ProviderInfo] = {
    "gpt-": ProviderInfo(sdk="openai", api_key_env="OPENAI_API_KEY"),
    "claude-": ProviderInfo(sdk="anthropic", api_key_env="ANTHROPIC_API_KEY"),
    "gemini-": ProviderInfo(
        sdk="openai",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_env="GOOGLE_API_KEY",
    ),
    "openrouter/": ProviderInfo(
        sdk="openai",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
    ),
}


def _resolve(model: str) -> tuple[ProviderInfo, str]:
    """Match model name to provider info and API model name.

    ``openrouter/`` prefix is stripped; models with ``/`` fallback to
    OpenRouter.
    """
    best = ""
    for prefix in _REGISTRY:
        if model.startswith(prefix) and len(prefix) > len(best):
            best = prefix

    if not best and "/" in model:
        best = "openrouter/"

    if best:
        info = _REGISTRY.get(best, _REGISTRY["openrouter/"])
        api_model = model.removeprefix("openrouter/") if best == "openrouter/" else model
        return info, api_model

    raise ValueError(
        f"Cannot infer provider for model '{model}'. "
        f"Known prefixes: {sorted(_REGISTRY.keys())}. "
        "Models containing '/' are routed to OpenRouter."
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_provider(cfg: APIAgentCfg) -> Provider:
    """Construct a callable provider from APIAgentCfg."""
    info, api_model = _resolve(cfg.model)
    api_key = os.environ.get(info.api_key_env, "")
    base_url = info.base_url

    if info.sdk == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(
            model=api_model,
            api_key=api_key,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            thinking_budget_tokens=cfg.thinking_budget_tokens,
        )
    from .openai_provider import OpenAIProvider
    return OpenAIProvider(
        model=api_model,
        api_key=api_key,
        base_url=base_url,
        temperature=cfg.temperature,
        max_completion_tokens=cfg.max_tokens,
        reasoning_effort=cfg.reasoning_effort,
    )
