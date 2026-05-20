"""verl-specific assembly — the ONLY file in ``spatial_gym.train`` that imports verl.

ADR (Phase 0, to evaluate at D2): plug a custom **sync** ``AgentLoopManager``
via ``config.actor_rollout_ref.rollout.agent.agent_loop_manager_class`` (FQN
string). Its ``generate_sequences(DataProto) -> DataProto`` wraps
``RolloutCollector.collect()``, tokenises the K×B conversations, and emits
one row per rollout grouped by ``variation_id`` for GRPO.

Why not ``AgentLoopBase`` (verl's documented multi-turn surface):
- ``AgentLoopWorker.generate_sequences`` runs one asyncio coroutine per
  rollout — ``asyncio.gather`` over ``len(batch)`` (agent_loop.py:521-529).
  Assumes per-rollout env independence.
- Isaac Sim is a process-level singleton; K×B envs share one simulator and
  MUST step together. Per-rollout coroutines would need an asyncio barrier
  to rendezvous on each batched ``env.step`` — doable, but buys nothing
  (single vLLM server ⇒ verl's per-rollout LB is irrelevant).
- A sync manager: one driver, one batched ``env.step`` per turn, K×B rows
  out per call; ~100 LoC for DataProto construction + Ray-actor wrapping.

Phase 0 = 1 Ray actor hosting (vec_env + collector + manager). Phase 3
(multi-task ⇒ multiple Ray actors) unchanged; "callable" option still
rejected (duplicates verl plumbing).

Until verl is installed (see ``SpatialGym_RLTraining/README.md`` "Install"),
this module raises ``ModuleNotFoundError`` on import — intentional. The
lighter ``gym_adapter`` / ``rollout_collector`` / ``reward`` are verl-free
and unit-tested in this package.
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

    # TODO(D2) — implement per ADR above:
    #   1. Ray actor owning vec_env + collector (Isaac-Sim singleton ⇒ 1 process).
    #   2. Subclass AgentLoopManager; override generate_sequences(DataProto) to
    #      call collector.collect(generate_fn, max_turns) where generate_fn calls
    #      server.generate.remote(prompt_ids=..., sampling_params=...) per active
    #      conversation and tokenises via the trainer tokenizer.
    #   3. Build per-rollout (prompt_ids, response_ids, response_mask); group by
    #      Rollout.variation_id; compute GRPO advantages (r - μ)/σ within group.
    #   4. Point config.actor_rollout_ref.rollout.agent.agent_loop_manager_class
    #      at the new class's FQN.
    raise NotImplementedError(
        "D2: implement SpatialGymAgentLoopManager — see ADR above and "
        "docs/training/01-phase0-checklist.md §D."
    )


__all__ = ["main", "Rollout"]
