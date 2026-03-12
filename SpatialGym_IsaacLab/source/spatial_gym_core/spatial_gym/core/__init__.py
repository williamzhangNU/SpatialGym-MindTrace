"""SpatialGym Core — base env, VLM env, orchestrator, agents, metrics."""

from .base_env import BaseSpatialEnv
from .base_env_cfg import BaseSpatialEnvCfg, BaseSpatialSceneCfg
from .metrics import compute_epistemic_ratio, compute_sgs_score
from .orchestrator import MultiTurnOrchestrator
from .orchestrator_cfg import OrchestratorCfg
from .utils import encode_image_to_base64
from .vlm_env import BaseVLMEnv
from .vlm_env_cfg import VLMEnvCfg, VLMImageCfg
