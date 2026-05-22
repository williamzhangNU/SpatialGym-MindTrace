"""verl integration — `SpatialGymAgentLoopManager` + `main()`.

THE ONLY file in `spatial_gym.train` that imports verl. **Full design:**
[docs/training/04-verl-runner-design.md](../../../../../../docs/training/04-verl-runner-design.md).

ADR (pin: verl v0.7.1 commit `bec9ef74`, validated 2026-05-21):

- Subclass `AgentLoopManager`, register via FQN
  `rollout.agent.agent_loop_manager_class` (design §1). Manager runs in
  driver process, Isaac Sim singleton naturally co-located. NOT
  `AgentLoopBase`: its per-row coroutine model (agent_loop.py:521-528)
  forces a barrier that defeats per-row concurrency (design §1.1).
- `vec_env` is injected via class-level `_INJECT` dict — trainer's call
  site (ray_trainer.py:838-843) takes exactly 4 fixed kw (design §8.2).
- Reuse verl's `AgentLoopWorker._postprocess` by stub-instantiating a worker
  in driver (design §8.3) — no manual DataProto packing.
- GRPO `(r-μ)/σ` is computed by verl from `non_tensor_batch["uid"]`
  (core_algos.py:268-331); we just transparent-pass the input uid.

Import-time fail-fast: this module raises `ModuleNotFoundError` until
verl is installed (`SpatialGym_RLTraining/README.md` "Install"). The
verl-free modules (`gym_adapter` / `reward` / `rollout_collector`) are
unit-tested independently.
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

    # GRPO invariant: env.num_repeats == actor.grpo.group_size == rollout.n
    # (verl auto-tiles K-row stub dataset by rollout.n; must match K×B env layout.
    # See docs/training/04-verl-runner-design.md §6.5.)
    rollout_n = cfg.rollout.get("n", None)
    assert env_cfg.num_repeats == cfg.actor.grpo.group_size == rollout_n, (
        f"env.num_repeats ({env_cfg.num_repeats}) must equal "
        f"actor.grpo.group_size ({cfg.actor.grpo.group_size}) and "
        f"rollout.n ({rollout_n}). See docs/training/04-verl-runner-design.md §6.5."
    )

    vlm_env = make_vlm_env(task_id, env_cfg=env_cfg)
    vec_env = SpatialGymVecEnv(vlm_env)
    reward_cfg = TrainRewardCfg(**OmegaConf.to_container(cfg.train.reward, resolve=True))
    collector = RolloutCollector(vec_env, reward_cfg)

    # TODO(D2) — implement per docs/training/04-verl-runner-design.md §8 skeleton.
    # Sub-checklist (each independently verifiable; see §10):
    #   D2.1  Generate K-row stub parquet (scripts/build_stub_dataset.py).
    #   D2.2  SpatialGymAgentLoopManager skeleton — import + instantiate.
    #   D2.3  _tokenize_convo / _tokenize_last_user (apply_chat_template + Image.fromarray).
    #   D2.4  _to_agent_loop_output + _pack_dataproto (reuse verl _postprocess via stub
    #         AgentLoopWorker; see design §8.3).
    #   D2.5  5-step dry run via scripts/train_grpo.py.
    raise NotImplementedError(
        "D2: implement SpatialGymAgentLoopManager — see "
        "docs/training/04-verl-runner-design.md §8 (skeleton) + §10 (checklist)."
    )


__all__ = ["main", "Rollout"]
