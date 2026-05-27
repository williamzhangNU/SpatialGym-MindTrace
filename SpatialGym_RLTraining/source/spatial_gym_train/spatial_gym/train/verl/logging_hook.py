"""verl-aware observability for ``RolloutManager``.

Two concerns:
1. **Wandb rollout logging** — bridges verl ``DataProto.meta_info`` to the
   verl-agnostic :func:`~spatial_gym.train.wandb_logging.log_rollouts`.
2. **Step timing** — ``_Timer`` accumulates wall-clock into a dict that
   manager writes to ``meta_info["timing"]``; verl's ``compute_timing_metrics``
   auto-pushes ``timing_s/{name}`` panels alongside its own timings.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..rollout_collector import Rollout
from ..wandb_logging import log_rollouts

if TYPE_CHECKING:
    from PIL import Image
    from verl.protocol import DataProto

__all__ = ["Timer", "WandbLoggerCfg", "WandbRolloutLogger"]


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


class Timer:
    """Accumulating ``perf_counter`` context manager for step-level timing.

    Usage::

        timing: dict[str, float] = {}
        for turn in range(max_turns):
            with Timer(timing, "vllm_gen"):
                ...  # wall-clock added to timing["vllm_gen"]
    """

    def __init__(self, bucket: dict[str, float], key: str) -> None:
        self._bucket = bucket
        self._key = key

    def __enter__(self) -> Timer:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self._bucket[self._key] = self._bucket.get(self._key, 0.0) + (
            time.perf_counter() - self._t0
        )
