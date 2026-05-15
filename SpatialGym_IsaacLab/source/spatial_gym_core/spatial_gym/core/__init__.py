"""SpatialGym Core — base env, VLM env, orchestrator, agents, metrics."""

from .assets import AssetEntry, load_manifest, select_and_flatten_assets
from .base_env import BaseSpatialEnv
from .base_env_cfg import BaseSpatialEnvCfg, BaseSpatialSceneCfg
from .dynamics import (
    ActionEdge,
    ActionPath,
    BaseDynamicsEnv,
    BaseTaskGraph,
    DistractorSampler,
    DistractorSamplerCfg,
    ForwardDynamicsMCCfg,
    ForwardDynamicsMCEnv,
    ForwardDynamicsMCMetrics,
    MCQuestion,
    RandomDistractorSampler,
    StateNode,
    VLMForwardDynamicsMCEnv,
    VLMForwardDynamicsMCEnvCfg,
)
from .metrics import BaseTaskMetrics, RunMetrics, TurnRecord
from .orchestrator import MultiTurnOrchestrator
from .orchestrator_cfg import OrchestratorCfg
from .vlm_env import NOOP, BaseMultiTurnVLMEnv, BaseVLMEnv, make_act_idx
from .vlm_env_cfg import VLMEnvCfg

from .scenes import GridSceneCfg, StudioBoothSceneCfg
from .utils import compute_axes_poses, create_axes_markers, derive_seed
