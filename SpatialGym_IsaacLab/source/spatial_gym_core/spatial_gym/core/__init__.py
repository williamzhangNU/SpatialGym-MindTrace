"""SpatialGym Core — base env, VLM env, orchestrator, agents, metrics."""

from .assets import AssetEntry, get_default_assets_dir, load_manifest
from .base_env import BaseSpatialEnv
from .base_env_cfg import BaseSpatialEnvCfg, BaseSpatialSceneCfg
from .metrics import compute_epistemic_ratio, compute_sgs_score
from .orchestrator import MultiTurnOrchestrator
from .orchestrator_cfg import OrchestratorCfg
from .vlm_env import BaseVLMEnv
from .vlm_env_cfg import VLMEnvCfg, VLMImageCfg

from .utils import compute_axes_poses, create_axes_markers, derive_seed
