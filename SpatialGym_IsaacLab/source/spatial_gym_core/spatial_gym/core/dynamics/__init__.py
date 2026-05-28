"""Dynamics subpackage — graph-based state-transition wrappers.

Public surface:
    - Primitives:               StateNode, ActionEdge, ActionPath
    - ABCs:                     BaseTaskGraph, BaseDynamicsEnv
    - MC payloads:              ForwardMCQuestion, InverseMCQuestion
    - Shared cfg:               DistractorSamplerCfg
    - State distractor sampling (FD-MC):
        StateDistractorSampler, RandomStateDistractorSampler
    - Path distractor sampling (ID-MC):
        PathDistractorSampler, RandomPathDistractorSampler
    - FD-MC sim/VLM/metrics:
        ForwardDynamicsMCEnv, ForwardDynamicsMCCfg, ForwardDynamicsMCMetrics,
        VLMForwardDynamicsMCEnv, VLMForwardDynamicsMCEnvCfg
    - ID-MC sim/VLM/metrics:
        InverseDynamicsMCEnv, InverseDynamicsMCCfg, InverseDynamicsMCMetrics,
        VLMInverseDynamicsMCEnv, VLMInverseDynamicsMCEnvCfg
"""

from .base import (
    ActionEdge,
    ActionPath,
    BaseDynamicsEnv,
    BaseTaskGraph,
    StateNode,
)
from .forward_mc import (
    ForwardDynamicsMCCfg,
    ForwardDynamicsMCEnv,
    ForwardDynamicsMCMetrics,
    RandomStateDistractorSampler,
    StateDistractorSampler,
    VLMForwardDynamicsMCEnv,
    VLMForwardDynamicsMCEnvCfg,
)
from .inverse_mc import (
    InverseDynamicsMCCfg,
    InverseDynamicsMCEnv,
    InverseDynamicsMCMetrics,
    PathDistractorSampler,
    RandomPathDistractorSampler,
    VLMInverseDynamicsMCEnv,
    VLMInverseDynamicsMCEnvCfg,
)
from .mc import (
    DistractorSamplerCfg,
    ForwardMCQuestion,
    InverseMCQuestion,
)
