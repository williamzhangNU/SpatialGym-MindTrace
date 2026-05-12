"""Spatial Relation task — gym registration."""

import gymnasium as gym

from .spatial_relation_env_cfg import SpatialRelationEnvCfg

gym.register(
    id="SpatialGym-SpatialRelation-v0",
    entry_point=f"{__name__}.spatial_relation_env:SpatialRelationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spatial_relation_env_cfg:SpatialRelationEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)

# Forward-Dynamics + Multiple-Choice (FD-MC) evaluation mode.
gym.register(
    id="SpatialGym-SpatialRelation-FD-MC-v0",
    entry_point=f"{__name__}.spatial_relation_env:SpatialRelationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.spatial_relation_env_cfg:SpatialRelationEnvCfg",
        "task_graph_entry_point": f"{__name__}.spatial_relation_graph:SpatialRelationGraph",
        "fd_cfg_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsMCCfg",
        "vlm_cfg_entry_point": "spatial_gym.core.dynamics:VLMForwardDynamicsMCEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
