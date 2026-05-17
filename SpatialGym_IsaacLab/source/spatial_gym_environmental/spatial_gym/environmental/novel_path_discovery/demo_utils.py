"""Runtime helpers for Novel Path Discovery.

Demo paths themselves are computed offline (``precompute_npd_demo.py``); this
module only converts a stored state path into the keyframe sequence the VLM
agent sees at turn 0.
"""

from __future__ import annotations

from typing import Sequence

from .constants import KEYFRAME_FORWARD_CAP


# Yaw-delta → turn action name. Reverse of ``ACT_IDX`` semantics for display only.
_YAW_DIFF_TO_TURN: dict[int, str] = {1: "turn_left", 3: "turn_right", 2: "turn_back"}


def extract_keyframes(
    state_path: Sequence[Sequence[int]],
    cap: int = KEYFRAME_FORWARD_CAP,
) -> list[tuple[tuple[int, int, int], str]]:
    """Convert a state path into ``(state, label)`` keyframes for turn-0 display.

    Consecutive ``move_forward`` single-steps merge into chunks of up to
    ``cap`` steps (default 3 — matches the demo generator's
    ``MAX_CONSECUTIVE_FORWARDS``). Turns are never merged. The first frame is
    labelled ``"Start state"``; the last frame's label is suffixed with
    ``"(Goal state)"``.

    Args:
        state_path: Sequence of ``(ix, iy, yaw_idx)`` states. First is the
            Start, last is the Goal; intermediate states represent each
            forward or turn transition in the demo BFS path.
        cap: Maximum ``move_forward`` chunk size. Defaults to
            :data:`KEYFRAME_FORWARD_CAP`.

    Returns:
        ``[(state, label), ...]`` — ``state`` is the ``(ix, iy, yaw)`` tuple
        at the keyframe end; ``label`` is the human-readable caption.
    """
    if not state_path:
        return []

    start = tuple(int(x) for x in state_path[0])  # type: ignore[assignment]
    keyframes: list[tuple[tuple[int, int, int], str]] = [(start, "Start state")]

    for i in range(1, len(state_path)):
        prev = tuple(int(x) for x in state_path[i - 1])
        cur = tuple(int(x) for x in state_path[i])
        if cur[2] == prev[2]:
            # Forward step (pos changed, yaw unchanged).
            last_state, last_label = keyframes[-1]
            if last_label.startswith("after move_forward"):
                cnt = int(last_label.split()[-1])
                if cnt < cap and last_state[2] == cur[2]:
                    keyframes[-1] = (cur, f"after move_forward {cnt + 1}")
                    continue
            keyframes.append((cur, "after move_forward 1"))
        else:
            # In-place rotation (pos same, yaw differs).
            yaw_diff = (cur[2] - prev[2]) % 4
            tname = _YAW_DIFF_TO_TURN.get(yaw_diff, "turn_left")
            keyframes.append((cur, f"after {tname}"))

    # Invariant: preprocess emits ``L_demo ≥ 9`` (= 1.5 × L_opt_LO),
    # so any accepted demo path has ≥ 2 keyframes (start + ≥ 1 transition).
    # The empty-path early-exit above already covers the degenerate
    # ``state_path == []`` case.
    assert len(keyframes) > 1, (
        "preprocess invariant violated: extracted keyframes < 2 "
        "(demo_path must have ≥ 1 transition, i.e. len(state_path) ≥ 2)"
    )
    last_state, last_label = keyframes[-1]
    keyframes[-1] = (last_state, f"{last_label} (Goal state)")
    return keyframes


def format_executed(
    sequence: list[tuple[str, int]] | None,
    walked: int,
    blocked: bool,
) -> tuple[str, str]:
    """Build ``(executed_actions_text, failed_clause)`` for the per-turn feedback.

    ``sequence`` is the parsed agent input (list of ``(name, multiplier)``).
    ``walked`` is the per-turn step count from ``apply_forward_tensor``'s
    ``walked_cells`` + per-rotation +1. ``blocked`` is the env's
    ``action_failed`` flag.

    Executed-actions list is for THIS turn only (not episode-cumulative);
    failed-clause names the first blocked token.

    Three terminal cases for the loop break:

    - ``blocked=True`` and ``cost > remaining``: the offending token is
      recorded in ``failed_clause`` and the rest of the sequence is dropped.
    - ``blocked=False`` and ``cost > remaining`` with ``remaining > 0``: the
      token partial-walked into the Goal and terminated the sequence; it IS
      counted as executed.
    - ``blocked=False`` and ``remaining == 0`` with tokens remaining: a prior
      token reached the Goal; subsequent tokens were dropped (not executed,
      not failed).
    """
    if not sequence:
        return "(none)", ""
    executed: list[str] = []
    blocked_token: str | None = None
    remaining = walked
    for name, mult in sequence:
        cost = mult if name == "move_forward" else 1
        token = f"{name} {mult}" if name == "move_forward" and mult > 1 else name
        if remaining >= cost:
            executed.append(token)
            remaining -= cost
        elif blocked:
            blocked_token = token
            break
        elif remaining > 0:
            # Partial-walk into Goal — token counted as executed.
            executed.append(token)
            break
        else:
            # remaining == 0 and not blocked: prior token entered Goal; drop.
            break
    executed_text = ", ".join(executed) if executed else "(none)"
    failed_clause = f". Failed: {blocked_token} (blocked by wall)" if blocked_token else ""
    return executed_text, failed_clause
