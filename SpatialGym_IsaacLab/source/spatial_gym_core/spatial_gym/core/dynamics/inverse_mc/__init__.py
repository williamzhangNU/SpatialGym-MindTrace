"""Inverse Dynamics + Multiple-Choice (ID-MC) wrappers — sim layer + VLM layer.

Public surface:
    - Cfg:        InverseDynamicsMCCfg, VLMInverseDynamicsMCEnvCfg
    - Sim layer:  InverseDynamicsMCEnv
    - VLM layer:  VLMInverseDynamicsMCEnv
    - Metrics:    InverseDynamicsMCMetrics
"""

from .cfg import InverseDynamicsMCCfg, VLMInverseDynamicsMCEnvCfg
from .metrics import InverseDynamicsMCMetrics
from .sim import InverseDynamicsMCEnv
from .vlm import VLMInverseDynamicsMCEnv

__all__ = [
    "InverseDynamicsMCCfg",
    "InverseDynamicsMCEnv",
    "InverseDynamicsMCMetrics",
    "VLMInverseDynamicsMCEnv",
    "VLMInverseDynamicsMCEnvCfg",
]
