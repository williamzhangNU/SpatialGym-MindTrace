"""SpatialGym RL training extension.

Sibling to ``spatial_gym.core`` / ``spatial_gym.figural`` / ``spatial_gym.environmental``.
Adds the verl-facing layer (gym adapter, rollout collector, reward shaping, runner).

Strict dependency rule (enforced by §4 of docs/training/02-directory-structure.md):
- ``gym_adapter`` / ``rollout_collector`` / ``reward`` MUST NOT import verl / openrlhf / trl / ray.
- ``verl_runner`` is the only file allowed to import verl.
"""

from .gym_adapter import SpatialGymVecEnv, make_vlm_env
from .reward import TrainRewardCfg, compute_trajectory_reward
from .rollout_collector import Rollout, RolloutCollector

__all__ = [
    "Rollout",
    "RolloutCollector",
    "SpatialGymVecEnv",
    "TrainRewardCfg",
    "compute_trajectory_reward",
    "make_vlm_env",
]
