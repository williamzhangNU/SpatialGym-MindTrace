"""SpatialGym Core — base env, VLM env, orchestrator, agents, metrics."""

from .assets import AssetEntry, load_manifest, select_and_flatten_assets
from .base_env import BaseSpatialEnv
from .base_env_cfg import BaseSpatialEnvCfg, BaseSpatialSceneCfg
# Only primitives are re-exported here; form-specific MC symbols stay in ``core.dynamics``.
from .dynamics import (
    ActionEdge,
    ActionPath,
    BaseDynamicsEnv,
    BaseTaskGraph,
    StateNode,
)
from .metrics import BaseTaskMetrics, RunMetrics, TurnRecord
from .orchestrator import MultiTurnOrchestrator
from .orchestrator_cfg import OrchestratorCfg
from .scenes import GridSceneCfg, StudioBoothSceneCfg
from .utils import compute_axes_poses, create_axes_markers, derive_seed
from .vlm_env import NOOP, BaseMultiTurnVLMEnv, BaseVLMEnv, make_act_idx
from .vlm_env_cfg import VLMEnvCfg
