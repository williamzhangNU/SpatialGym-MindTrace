"""verl entry — ``main()``: build env + inject hooks → ``run_ppo``. Design: docs/training/verl-design.md."""

from __future__ import annotations

from omegaconf import DictConfig, OmegaConf
from verl.trainer.main_ppo import run_ppo

from .gym_adapter import SpatialGymVecEnv, make_vlm_env
from .hydra_decorator import resolve_env_cfg
from .reward import TrainRewardCfg
from .rollout_collector import Rollout
from .verl import SpatialGymAgentLoopManager
from .verl.logging_hook import WandbLoggerCfg, WandbRolloutLogger

__all__ = ["Rollout", "SpatialGymAgentLoopManager", "main"]


def main(task_id: str, cfg: DictConfig) -> None:
    """Resolve EnvCfg + build vec_env → write ``_INJECT`` → ``run_ppo(cfg)``.

    Extra top-level keys (``env`` / ``train``) ride along; verl's
    ``validate_config`` only reads specific ``actor_rollout_ref`` / ``data`` /
    ``algorithm`` / ``trainer`` paths and ignores the rest.
    """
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
        f"env.max_episode_steps ({env_cfg.max_episode_steps}) — "
        "otherwise env-side truncation never reaches the trainer."
    )

    vlm_env = make_vlm_env(task_id, env_cfg=env_cfg)
    vec_env = SpatialGymVecEnv(vlm_env)
    reward_cfg = TrainRewardCfg(**OmegaConf.to_container(cfg.train.reward, resolve=True))
    wandb_logger = WandbRolloutLogger(
        WandbLoggerCfg(**OmegaConf.to_container(cfg.wandb, resolve=True))
    )

    # MUST set _INJECT before run_ppo — Ray actors started after run_ppo
    # can't see later mutations of this class attr.
    SpatialGymAgentLoopManager._INJECT = {
        "vec_env": vec_env,
        "train_reward_cfg": reward_cfg,
        "max_turns": cfg.train.max_turns,
        "wandb_logger": wandb_logger,
    }
    run_ppo(cfg)
