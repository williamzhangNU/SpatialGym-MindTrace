"""SpatialGym protocol — pure-Python contract layer.

Single source of truth for everything env (Isaac Lab side) and training (RL
side) exchange. Lives at the ``spatial_gym`` namespace root so importing it
does NOT pull Isaac Lab into the chain — that's the whole point.

Shared surface:
- Conversation : ``MessageContent`` / ``Message`` / ``Conversation`` / ``VLMAgent``
- Trajectory   : ``TurnRecord`` + ``make_turn_record`` builder
- Constants    : ``IMAGE_PLACEHOLDER``, ``NOOP``
- Builders     : ``init_conversation`` / ``append_user`` / ``append_assistant`` / ``build_user_content``

``spatial_gym.core.*`` modules re-export from here for back-compat.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

# --- Reserved tokens ---

IMAGE_PLACEHOLDER: str = "<IMAGE>"
"""Marker in observation text where an image should be spliced in by
:func:`build_user_content`."""

NOOP: str = "noop"
"""Reserved action name (NOT user-facing). ``BaseMultiTurnVLMEnv`` uses it for two roles:

- **Parse-failure fallback** — agent's text doesn't match any task action.
- **Inactive-env filler** — once an env terminates, the wrapper substitutes
  ``NOOP`` so the batched ``step`` still has one action per env.

If a VLM literally emits the string ``"noop"`` it is treated as a parse failure
(tasks never list this name in their user-facing action_set), which is safe.
"""


# --- Conversation types ---

@dataclass
class MessageContent:
    """One block within a message — either text or image, not both."""

    type: str  # "text" or "image"
    text: str | None = None
    image: np.ndarray | None = None  # (H, W, 3) uint8


@dataclass
class Message:
    """A single message in a conversation."""

    role: str  # "system" / "user" / "assistant"
    content: list[MessageContent] = field(default_factory=list)


Conversation = list[Message]


@runtime_checkable
class VLMAgent(Protocol):
    """Stateless VLM — conversation history is owned by the caller."""

    def act(self, conversations: list[Conversation]) -> list[str]:
        """One text action per input conversation."""
        ...


# --- Trajectory record ---

@dataclass
class TurnRecord:
    """Schema of one turn in a trajectory.

    Both ``MultiTurnOrchestrator`` (eval) and ``RolloutCollector`` (train) write
    turn dicts of this exact shape via :func:`make_turn_record`, so offline
    analysis can consume both interchangeably.
    """

    turn: int
    raw_text: str
    parsed_action: str
    reward: float
    terminated: bool
    truncated: bool
    success: bool


def make_turn_record(
    *,
    turn: int,
    raw_text: str,
    parsed_action: str,
    reward: float,
    terminated: bool,
    truncated: bool,
    success: bool,
    extras: dict[str, float] | None = None,
) -> dict:
    """Canonical per-turn dict: ``TurnRecord`` fields + optional ``extras`` namespace.

    In:  Python scalars (callers extract from torch tensors first — keep this
         function framework-free).
    Out: dict with the 7 ``TurnRecord`` fields, plus ``{"extras": {...}}`` iff non-empty.
    """
    d = dataclasses.asdict(TurnRecord(
        turn=turn, raw_text=raw_text, parsed_action=parsed_action,
        reward=reward, terminated=terminated, truncated=truncated, success=success,
    ))
    if extras:
        d["extras"] = extras
    return d


# --- Conversation builders ---

def build_user_content(text: str, images: list[np.ndarray]) -> list[MessageContent]:
    """Interleave ``images`` into ``text`` at :data:`IMAGE_PLACEHOLDER` positions.

    In:  text="A <IMAGE> B <IMAGE>", images=[img0, img1]
    Out: [text("A"), image(img0), text("B"), image(img1)]

    Text without placeholders has all images prepended.
    Raises ``AssertionError`` if placeholder count ≠ ``len(images)``.
    """
    num_placeholders = text.count(IMAGE_PLACEHOLDER)
    if num_placeholders == 0:
        text = IMAGE_PLACEHOLDER * len(images) + text
        num_placeholders = len(images)

    assert num_placeholders == len(images), (
        f"Expected {num_placeholders} images for {num_placeholders} placeholders, got {len(images)}"
    )
    content: list[MessageContent] = []
    for i, part in enumerate(text.split(IMAGE_PLACEHOLDER)):
        if part.strip():
            content.append(MessageContent(type="text", text=part.strip()))
        if i < num_placeholders:
            content.append(MessageContent(type="image", image=images[i]))
    return content


def init_conversation(
    system_prompt: str, obs_text: str, obs_images: list[np.ndarray],
) -> Conversation:
    """First 2-message conversation.

    Out: ``[Message(system, [text]), Message(user, build_user_content(...))]``
    """
    return [
        Message(role="system", content=[MessageContent(type="text", text=system_prompt)]),
        Message(role="user", content=build_user_content(obs_text, obs_images)),
    ]


def append_assistant(conv: Conversation, text: str) -> None:
    """Append ``Message(assistant, [text(text)])`` to ``conv`` in place."""
    conv.append(Message(role="assistant", content=[MessageContent(type="text", text=text)]))


def append_user(conv: Conversation, obs_text: str, obs_images: list[np.ndarray]) -> None:
    """Append ``Message(user, build_user_content(obs_text, obs_images))`` to ``conv`` in place."""
    conv.append(Message(role="user", content=build_user_content(obs_text, obs_images)))
