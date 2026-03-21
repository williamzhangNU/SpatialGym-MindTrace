"""OrchestratorCfg — configuration for the multi-turn orchestrator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OrchestratorCfg:
    """Orchestrator configuration. Independent from EnvCfg/VLMEnvCfg/AgentCfg."""

    mode: str = "eval"  # "eval" or "train"
    max_turns: int = 10
    log_dir: str = "logs/"
    save_trajectories: bool = True
    log_image_envs: int | None = None  # save images for first N envs; None = all
