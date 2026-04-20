"""VLMEnvCfg — configuration for VLM environments."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VLMEnvCfg:
    """Base VLM env config.

    ``action_set`` holds only the task's real, user-facing actions. The hidden
    ``"noop"`` action is injected automatically by ``BaseVLMEnv`` at index 0 —
    tasks must not list it here.
    """

    action_set: list[str] = field(default_factory=list)
    system_prompt_template: str = ""
