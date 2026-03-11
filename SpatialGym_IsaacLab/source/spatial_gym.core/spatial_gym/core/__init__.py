"""SpatialGym Core — base env, VLM wrapper, orchestrator, agents, metrics."""

from .base_env import BaseSpatialEnv
from .base_env_cfg import BaseSpatialEnvCfg
from .metrics import compute_sgs_score, compute_epistemic_ratio
from .orchestrator import MultiTurnOrchestrator
from .orchestrator_cfg import OrchestratorCfg
from .utils import encode_image_to_base64
from .wrapper import BaseVLMWrapper
from .wrapper_cfg import RenderCfg, WrapperCfg
