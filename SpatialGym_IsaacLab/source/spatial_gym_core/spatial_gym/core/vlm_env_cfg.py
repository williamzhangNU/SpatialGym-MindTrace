"""VLMEnvCfg — configuration for VLM environments.

Also defines the shared ``NOOP`` constant and ``make_act_idx`` helper used by
both ``BaseMultiTurnVLMEnv`` and ``BaseTaskMetrics`` so tasks never spell ``"noop"``
or compute the ``+1`` index offset themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Reserved action name auto-prepended by ``BaseMultiTurnVLMEnv`` at index 0
# — both parse-failure fallback and inactive-env filler. Tasks must not list it.
NOOP: str = "noop"


def make_act_idx(actions: tuple[str, ...] | list[str]) -> dict[str, int]:
    """Map task action names to their tensor indices (1-based; ``NOOP`` occupies 0)."""
    return {a: i + 1 for i, a in enumerate(actions)}


@dataclass
class VLMEnvCfg:
    """Base VLM env config — ``action_set`` holds only user-facing actions (``NOOP`` is auto-injected)."""

    action_set: list[str] = field(default_factory=list)
    system_prompt_template: str = ""
