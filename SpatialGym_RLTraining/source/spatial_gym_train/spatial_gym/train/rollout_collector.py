"""``RolloutCollector`` — runs the multi-turn loop, emits one ``Rollout`` per env.

Same loop shape as ``MultiTurnOrchestrator`` (active mask, null filler, system
+ user-first conversation) but emits training-ready ``Rollout`` dataclasses
with rewards composed from :mod:`.reward` — no logging side-effects.

Token-level fields (``prompt_ids`` / ``response_ids`` / log-probs / masks) are
out of scope: verl's rollout worker owns the tokenizer + KV cache. The
collector emits text-level rollouts; ``verl_runner`` tokenises on the way into
the trainer.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from spatial_gym.protocol import (
    Conversation,
    TurnRecord,
    append_assistant,
    append_user,
    init_conversation,
    make_turn_record,
)

from .reward import TrainRewardCfg, compute_trajectory_reward

if TYPE_CHECKING:
    from .gym_adapter import SpatialGymVecEnv

GenerateFn = Callable[[list[Conversation]], list[str]]
"""Stateless text-action generator: one string out per input conversation.

Verb mirrors verl's ``AsyncLLMServerManager.generate(...)``; the collector
doesn't care whether the backend is a vLLM batched-generate, ``VLMAgent.act``,
or a Ray actor — anything matching this shape works.
"""


@dataclass
class Rollout:
    """One env's trajectory worth of training data.

    ``variation_id`` is the GRPO group id — rollouts sharing it started from the
    same prompt. ``turns`` is a list of dicts in :class:`TurnRecord` schema so
    eval and training logs are byte-identical.
    """

    env_idx: int
    variation_id: int
    conversation: Conversation
    turns: list[dict]
    reward: float
    success: bool
    turn_count: int
    info: dict = field(default_factory=dict)


class RolloutCollector:
    """One ``collect(vlm, max_turns)`` call → ``list[Rollout]`` (length ``num_envs``)."""

    def __init__(self, env: SpatialGymVecEnv, reward_cfg: TrainRewardCfg) -> None:
        self.env = env
        self.reward_cfg = reward_cfg

    def collect(self, generate_fn: GenerateFn, max_turns: int) -> list[Rollout]:
        """Drive ``num_envs`` parallel rollouts up to ``max_turns`` turns each.

        In:  ``generate_fn`` — batched text-action generator, called once per
             turn with only the active envs' conversations (inactive slots get
             ``null_action`` filled by the wrapper, not by ``generate_fn``).
             ``max_turns`` — hard cap on turns per rollout.
        Out: ``list[Rollout]`` of length ``self.env.num_envs`` (one per env).
        """
        obs, _info = self.env.reset()
        n = self.env.num_envs
        null_action = self.env.null_action

        conversations: list[Conversation] = [
            init_conversation(self.env.system_prompt, obs["text"][i], obs["image"][i])
            for i in range(n)
        ]
        trajectories: list[list[dict]] = [[] for _ in range(n)]

        for turn in range(max_turns):
            active_indices = [i for i in range(n) if self.env.active_mask[i]]
            if not active_indices:
                break

            active_responses = generate_fn([conversations[i] for i in active_indices])
            text_actions = [null_action] * n
            for idx, resp in zip(active_indices, active_responses):
                text_actions[idx] = resp

            obs, rewards, terminated, truncated, info = self.env.step(text_actions)
            parsed, success_flags = info["parsed_actions"], info["success"]

            for i in active_indices:
                append_assistant(conversations[i], text_actions[i])
                trajectories[i].append(make_turn_record(
                    turn=turn,
                    raw_text=text_actions[i],
                    parsed_action=parsed[i],
                    reward=float(rewards[i].item()),
                    terminated=bool(terminated[i]),
                    truncated=bool(truncated[i]),
                    success=bool(_scalar(success_flags[i])),
                ))
                if not (bool(terminated[i]) or bool(truncated[i])):
                    append_user(conversations[i], obs["text"][i], obs["image"][i])

        return [
            Rollout(
                env_idx=i,
                variation_id=self.env.variation_id(i),
                conversation=conversations[i],
                turns=trajectories[i],
                reward=compute_trajectory_reward(trajectories[i], self.reward_cfg),
                success=bool(trajectories[i][-1]["success"]) if trajectories[i] else False,
                turn_count=len(trajectories[i]),
            )
            for i in range(n)
        ]


def _scalar(x):
    """Tensor → Python scalar, or pass-through if already a scalar."""
    return x.item() if hasattr(x, "item") else x


def turn_record_keys() -> list[str]:
    """Field names of :class:`spatial_gym.protocol.TurnRecord` — schema of ``Rollout.turns`` entries."""
    return [f.name for f in dataclasses.fields(TurnRecord)]
