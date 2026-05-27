"""verl entry — ``main()``: build env + inject hooks → drive ``TaskRunner``. Design: docs/training/verl-design.md."""

from __future__ import annotations

import ray
from omegaconf import DictConfig, OmegaConf
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.main_ppo import TaskRunner

from .gym_adapter import SpatialGymVecEnv, make_vlm_env
from .hydra_decorator import resolve_env_cfg
from .reward import TrainRewardCfg
from .rollout_collector import Rollout
from .verl import RolloutManager, RolloutManagerContext
from .verl import manager as _manager_mod
from .verl.logging_hook import WandbLoggerCfg, WandbRolloutLogger

__all__ = ["Rollout", "RolloutManager", "main"]


def main(task_id: str, cfg: DictConfig) -> None:
    """Resolve EnvCfg + build vec_env → inject hooks → drive ``TaskRunner`` in-process."""
    env_cfg = resolve_env_cfg(task_id, cfg.env)

    rollout_n = cfg.actor_rollout_ref.rollout.n
    val_n = cfg.actor_rollout_ref.rollout.val_kwargs.n
    # K×B shape parity across env / train rollout / val rollout — any drift crashes manager.
    assert env_cfg.num_repeats == rollout_n == val_n, (
        f"env.num_repeats ({env_cfg.num_repeats}) must equal both "
        f"rollout.n ({rollout_n}) and rollout.val_kwargs.n ({val_n})."
    )
    # Ceiling below env cap silently drops env-side truncation rewards.
    assert cfg.train.max_turns >= env_cfg.max_episode_steps, (
        f"train.max_turns ({cfg.train.max_turns}) must be >= "
        f"env.max_episode_steps ({env_cfg.max_episode_steps})."
    )
    # verl exits when epoch×batches exhausts (ray_trainer.py:1286); stub parquet
    # gives 1 batch/epoch, so total_epochs must outscale total_training_steps.
    assert cfg.trainer.total_epochs >= cfg.trainer.total_training_steps, (
        f"trainer.total_epochs ({cfg.trainer.total_epochs}) must be >= "
        f"total_training_steps ({cfg.trainer.total_training_steps})."
    )

    vlm_env = make_vlm_env(task_id, env_cfg=env_cfg)
    vec_env = SpatialGymVecEnv(vlm_env)
    reward_cfg = TrainRewardCfg(**OmegaConf.to_container(cfg.train.reward, resolve=True))
    wandb_logger = WandbRolloutLogger(
        WandbLoggerCfg(**OmegaConf.to_container(cfg.wandb, resolve=True))
    )

    _manager_mod._ctx = RolloutManagerContext(
        vec_env=vec_env,
        train_reward_cfg=reward_cfg,
        max_turns=cfg.train.max_turns,
        wandb_logger=wandb_logger,
    )

    if cfg.trainer.get("val_only", False):
        cfg.actor_rollout_ref.actor.optim = None
        cfg.actor_rollout_ref.actor.fsdp_config.model_dtype = "bf16"
        cfg.actor_rollout_ref.actor.use_kl_loss = False
        cfg.trainer.val_before_train = True

    # In-process TaskRunner: AgentLoopManager.create() must run where vec_env lives.
    if not ray.is_initialized():
        ray.init(runtime_env=get_ppo_ray_runtime_env())
    TaskRunner().run(cfg)
