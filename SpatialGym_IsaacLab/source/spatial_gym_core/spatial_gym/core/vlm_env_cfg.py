"""VLMEnvCfg — configuration for VLM environments."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VLMEnvCfg:
    """Base VLM env config. ``action_set[0]`` must be the null/no-op action."""

    action_set: list[str] = field(default_factory=list)
    system_prompt_template: str = ""
