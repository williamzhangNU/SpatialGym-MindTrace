"""verl-aware wandb logging adapter for ``SpatialGymAgentLoopManager``.

Bridges verl's ``DataProto.meta_info`` (step + validate flag) to the
verl-agnostic :func:`spatial_gym.train.wandb_logging.log_rollouts`. The
manager owns invocation, this module owns gating; ``wandb_logging.py`` owns
formatting + aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..rollout_collector import Rollout
from ..wandb_logging import log_rollouts

if TYPE_CHECKING:
    from PIL import Image
    from verl.protocol import DataProto

__all__ = ["WandbLoggerCfg", "WandbRolloutLogger"]


@dataclass
class WandbLoggerCfg:
    """Cadence + cap knobs; mirrors top-level ``wandb:`` block in yaml."""

    log_table_freq: int = 0          # 0 disables turn/trajectory tables; scalars still log
    log_table_max_envs: int = 4      # rows per table (variation-diverse pick)
    save_artifact_freq: int = 0      # >0: per-image gallery every N steps (heavy)


class WandbRolloutLogger:
    """Stateless callable: ``(prompts, rollouts, images) → None``."""

    def __init__(self, cfg: WandbLoggerCfg) -> None:
        self.cfg = cfg

    def __call__(
        self,
        prompts: DataProto,
        rollouts: list[Rollout],
        images_per_rollout: list[list[Image.Image]],
    ) -> None:
        cfg = self.cfg
        meta = prompts.meta_info or {}
        step = int(meta.get("global_steps", 0))   # verl always sets this (ray_trainer.py:539 / 1311)
        prefix = "val" if meta.get("validate", False) else "train"
        log_tables = cfg.log_table_freq > 0 and step % cfg.log_table_freq == 0
        log_gallery = cfg.save_artifact_freq > 0 and step % cfg.save_artifact_freq == 0

        log_rollouts(
            rollouts, step=step, prefix=prefix,
            images_per_rollout=images_per_rollout if (log_tables or log_gallery) else None,
            log_tables=log_tables, log_gallery=log_gallery,
            max_envs=cfg.log_table_max_envs,
        )
