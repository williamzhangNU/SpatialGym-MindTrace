"""verl-specific assembly — the ONLY file in ``spatial_gym.train`` that imports verl.

ADR (Phase 0): we adapt to verl via an ``AgentLoopBase`` subclass.

Rationale:
- verl ≥ v0.7 ships ``verl/experimental/agent_loop`` as the documented integration
  surface for multi-turn agentic RL (matches SpatialGym's observe → act → step).
- The subclass owns one rollout's worth of conversation history and yields
  text actions back to verl's rollout worker, which keeps tokenisation,
  log-probs, and KV-cache reuse inside verl. We do NOT roll our own tokeniser
  in the training loop.
- The Ray-Actor option is reserved for Phase 3 (multi-process); the callable
  option duplicates a lot of agent-loop infrastructure for no gain.

Until verl is installed (see ``SpatialGym_RLTraining/README.md`` "Install"),
this module raises ``ModuleNotFoundError`` on import — that's intentional and
expected. The lighter ``gym_adapter`` / ``rollout_collector`` / ``reward`` are
testable without verl and live in this package's unit tests.
"""

from __future__ import annotations

import verl  # noqa: F401 — fail fast at import if verl isn't installed
from omegaconf import DictConfig, OmegaConf

from .gym_adapter import SpatialGymVecEnv, make_vlm_env
from .hydra_decorator import resolve_env_cfg
from .reward import TrainRewardCfg
from .rollout_collector import Rollout, RolloutCollector


def main(task_id: str, cfg: DictConfig) -> None:
    """Build env + collector + reward, register with verl, run ``trainer.fit()``.

    Entry point called by :mod:`scripts.train_grpo` after ``AppLauncher`` is up.

    Args:
        task_id: Gym id (e.g. ``"SpatialGym-MentalRotation-v0"``); needed to
            instantiate the registered Env class around the resolved EnvCfg.
        cfg: Composed training config (``env`` / ``train`` / ``actor`` /
            ``rollout`` / ``trainer``). Schema in ``configs/_base/grpo_base.yaml``.
    """
    env_cfg = resolve_env_cfg(task_id, cfg.env)

    # GRPO invariant: each verl_runner asserts this exactly once.
    assert env_cfg.num_repeats == cfg.actor.grpo.group_size, (
        f"env.num_repeats ({env_cfg.num_repeats}) must equal "
        f"actor.grpo.group_size ({cfg.actor.grpo.group_size}) — see "
        "docs/training/02-directory-structure.md §K×B."
    )

    vlm_env = make_vlm_env(task_id, env_cfg=env_cfg)
    vec_env = SpatialGymVecEnv(vlm_env)
    reward_cfg = TrainRewardCfg(**OmegaConf.to_container(cfg.train.reward, resolve=True))
    collector = RolloutCollector(vec_env, reward_cfg)

    # TODO(phase-0): concrete AgentLoopBase subclass:
    #   1. Override ``run`` to call ``collector.collect(generate_fn, max_turns)``
    #      where ``generate_fn`` wraps verl's ``server_manager.generate``.
    #   2. Tokenise each ``Rollout.conversation`` with the trainer's tokenizer
    #      and emit (prompt_ids, response_ids, response_mask, advantage) tuples.
    #   3. Group by ``Rollout.variation_id`` for GRPO's group-relative advantage.
    raise NotImplementedError(
        "Phase 0 task: implement the AgentLoopBase subclass. "
        "See docs/training/01-phase0-checklist.md §verl integration + dry run."
    )


__all__ = ["main", "Rollout"]
