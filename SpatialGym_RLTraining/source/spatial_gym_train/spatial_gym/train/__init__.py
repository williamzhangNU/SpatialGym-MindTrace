"""SpatialGym RL training extension.

Sibling to ``spatial_gym.core`` / ``spatial_gym.figural`` / ``spatial_gym.environmental``.
Adds the verl-facing layer (gym adapter, rollout collector, reward shaping, runner).

Dependency rule: ``gym_adapter`` / ``rollout_collector`` / ``reward`` / ``hydra_decorator``
MUST NOT import verl / openrlhf / trl / ray. Only ``verl_runner`` + the ``verl/`` subpackage
touch verl.
"""

from .gym_adapter import SpatialGymVecEnv, make_vlm_env
from .reward import TrainRewardCfg, compute_trajectory_reward
from .rollout_collector import Rollout, RolloutCollector
from .wandb_logging import log_rollouts, summarize_rollouts

__all__ = [
    "Rollout",
    "RolloutCollector",
    "SpatialGymVecEnv",
    "TrainRewardCfg",
    "compute_trajectory_reward",
    "log_rollouts",
    "make_vlm_env",
    "summarize_rollouts",
]
