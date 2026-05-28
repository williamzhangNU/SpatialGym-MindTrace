"""Inverse Dynamics + Multiple-Choice (ID-MC) wrappers — sim layer + VLM layer.

Public surface:
    - Cfg:        InverseDynamicsMCCfg, VLMInverseDynamicsMCEnvCfg
    - Sim layer:  InverseDynamicsMCEnv
    - VLM layer:  VLMInverseDynamicsMCEnv
    - Metrics:    InverseDynamicsMCMetrics
    - Samplers:   PathDistractorSampler, RandomPathDistractorSampler
"""

from .cfg import InverseDynamicsMCCfg, VLMInverseDynamicsMCEnvCfg
from .distractors import PathDistractorSampler, RandomPathDistractorSampler
from .metrics import InverseDynamicsMCMetrics
from .sim import InverseDynamicsMCEnv
from .vlm import VLMInverseDynamicsMCEnv

__all__ = [
    "InverseDynamicsMCCfg",
    "InverseDynamicsMCEnv",
    "InverseDynamicsMCMetrics",
    "PathDistractorSampler",
    "RandomPathDistractorSampler",
    "VLMInverseDynamicsMCEnv",
    "VLMInverseDynamicsMCEnvCfg",
]
