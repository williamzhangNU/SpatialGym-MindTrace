"""VLMEnvCfg — configuration for VLM environments.

Also defines the shared ``NOOP`` constant and ``make_act_idx`` helper used by
both ``BaseVLMEnv`` and ``BaseTaskMetrics`` so tasks never spell ``"noop"``
or compute the ``+1`` index offset themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Reserved action name auto-prepended by ``BaseVLMEnv`` at action tensor index 0.
# Acts as both the parse-failure fallback and the ``null_action`` filler for
# inactive envs. Tasks must not list it in ``VLMEnvCfg.action_set``.
NOOP: str = "noop"


def make_act_idx(actions: tuple[str, ...] | list[str]) -> dict[str, int]:
    """Map task action names to their ``BaseVLMEnv`` tensor indices.

    Mirrors ``BaseVLMEnv.action_set = [NOOP, *cfg.action_set]``: index 0 is
    reserved for ``NOOP``; user actions start at 1 in declaration order.
    """
    return {a: i + 1 for i, a in enumerate(actions)}


@dataclass
class VLMEnvCfg:
    """Base VLM env config.

    ``action_set`` holds only the task's real, user-facing actions. The hidden
    ``NOOP`` action is injected automatically by ``BaseVLMEnv`` at index 0 —
    tasks must not list it here.
    """

    action_set: list[str] = field(default_factory=list)
    system_prompt_template: str = ""
