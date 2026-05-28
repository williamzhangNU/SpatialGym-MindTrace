"""Forward Dynamics + Multiple-Choice (FD-MC) wrappers — sim layer + VLM layer.

"MC" = multiple-choice. For other forms (free-form, inverse, multi-step) add a
sibling package (e.g. ``forward_freeform``, ``inverse_mc``).

Public surface:
    - Cfg:        ForwardDynamicsMCCfg, VLMForwardDynamicsMCEnvCfg
    - Sim layer:  ForwardDynamicsMCEnv
    - VLM layer:  VLMForwardDynamicsMCEnv
    - Metrics:    ForwardDynamicsMCMetrics
    - Samplers:   StateDistractorSampler, RandomStateDistractorSampler
"""

from .cfg import ForwardDynamicsMCCfg, VLMForwardDynamicsMCEnvCfg
from .distractors import RandomStateDistractorSampler, StateDistractorSampler
from .metrics import ForwardDynamicsMCMetrics
from .sim import ForwardDynamicsMCEnv
from .vlm import VLMForwardDynamicsMCEnv

__all__ = [
    "ForwardDynamicsMCCfg",
    "ForwardDynamicsMCEnv",
    "ForwardDynamicsMCMetrics",
    "RandomStateDistractorSampler",
    "StateDistractorSampler",
    "VLMForwardDynamicsMCEnv",
    "VLMForwardDynamicsMCEnvCfg",
]
