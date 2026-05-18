"""Constants specific to the Novel Path Discovery task.

Shared environmental primitives (``PoseState`` / ``YAW_ANGLES`` /
``FORWARD_DX/DY`` / ``ACTION_HELP_TEMPLATE``) live in
:mod:`spatial_gym.environmental.constants`.
"""

from __future__ import annotations

import re

from spatial_gym.core import make_act_idx


# Agent-facing actions (no ``done`` — episode auto-terminates on Goal entry).
ACTIONS: tuple[str, ...] = ("move_forward", "turn_left", "turn_right", "turn_back")
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Per-token regex: ``(name, optional unsigned multiplier)``. Sequence parser
# applies ``fullmatch`` so each comma-separated piece is exactly one token.
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})\b(?:\s*(\d+))?",
    re.IGNORECASE,
)

# ASCII ``,`` and full-width ``，`` (U+FF0C) — VLM tokenizers sometimes emit
# the full-width form.
TOKEN_SEP_RE: re.Pattern = re.compile(r"[,，]")

# Defensive sequence cap (not exposed in the prompt). Per-pair truncation is
# ``⌈0.85·L_demo⌉`` and ``L_demo ≤ 21``, so any reachable reply fits in 25
# atomic actions; ``step_states`` short-circuits idle columns so the higher
# cap is free at runtime.
K_MAX: int = 25
ACTION_SPACE: int = 2 * K_MAX

# Per-pair step budget = ``⌈MAX_STEP_RATIO · L_demo⌉``. Forces the agent below
# demo length so it must shortcut rather than echo the demo path.
MAX_STEP_RATIO: float = 0.85

# Demo keyframe image buffer. Worst-case is ``L_demo + 1`` (every sub-step
# its own keyframe, no consecutive-forward merge); preprocess caps
# ``L_demo ≤ 21`` so 22 strictly covers all reachable values. The runtime
# ``_reset_idx`` guard is defensive in case preprocess emits a longer demo.
K_MAX_KEYFRAMES: int = 22

# Demo keyframe extraction — consecutive ``move_forward`` chunks split at this
# count (matches ``MAX_CONSECUTIVE_FORWARDS`` in the demo generator).
KEYFRAME_FORWARD_CAP: int = 3

# Turn-count decay coefficient for the score metric.
TURN_PENALTY_ALPHA: float = 0.05
