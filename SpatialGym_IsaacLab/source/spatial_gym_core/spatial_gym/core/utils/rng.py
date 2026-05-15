"""Per-env RNG factories — namespaced, variation-keyed seeds for K×B replay.

Both helpers derive seeds via ``derive_seed(env.cfg.seed, namespace, variation_id)``
so the B repeats of one variation share a single seed (replay-friendly) while
different variations are decorrelated. The seed-derivation must remain
byte-identical across refactors — it underpins K×B reproducibility.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import torch

from .seed import derive_seed

if TYPE_CHECKING:
    from ..base_env import BaseSpatialEnv


def make_per_env_python_rngs(env: BaseSpatialEnv, namespace: str) -> list[random.Random]:
    """One ``random.Random`` per env, keyed by ``variation_id`` under ``namespace``."""
    seed = env.cfg.seed
    return [
        random.Random(derive_seed(seed, namespace, env.variation_ids[i].item()))
        for i in range(env.num_envs)
    ]


def make_per_env_torch_generators(
    env: BaseSpatialEnv,
    namespace: str,
    *,
    device: torch.device | str | None = None,
) -> list[torch.Generator]:
    """One ``torch.Generator`` per env, keyed by ``variation_id`` under ``namespace``.

    ``device=None`` → ``env.device``; pass ``"cpu"`` for cpu-only generators
    (e.g. visibility masks read by USD code).
    """
    seed = env.cfg.seed
    gen_device = env.device if device is None else device
    return [
        torch.Generator(device=gen_device).manual_seed(
            derive_seed(seed, namespace, env.variation_ids[i].item())
        )
        for i in range(env.num_envs)
    ]
