# SpatialGym

Isaac Lab extension for VLM spatial reasoning benchmark and GRPO training.

## Overview

SpatialGym provides a suite of 3D spatial reasoning tasks for evaluating and training Vision-Language Models (VLMs). Built on Isaac Lab's Direct workflow, it supports:

- **Figural-scale tasks** (tabletop): mental rotation, mental folding, active visual closure, etc.
- **Environmental-scale tasks** (navigation): novel path discovery, dynamic replanning, etc.
- **Two modes**: Evaluation (multi-turn VLM interaction) and Training (GRPO rollout generation)

### Architecture

Three Isaac Lab extensions with one-way dependencies:

```
spatial_gym.core          — base env, VLM env wrapper, orchestrator, agents, metrics
spatial_gym.figural       — figural-scale tasks (depends on core)
spatial_gym.environmental — environmental-scale tasks (depends on core)
```

### Data Flow

```
DirectRLEnv (tensor actions/obs)
    → BaseVLMEnvWrapper (text/image ↔ tensor translation)
        → MultiTurnOrchestrator (observe → act → step loop)
            → VLMAgent (RandomProxyAgent | APIAgent)
```

## Setup

Requires Isaac Lab (Isaac Sim 4.5+). Install all three extensions in editable mode:

```bash
cd SpatialGym_IsaacLab

# Install extensions (order matters: core first)
pip install -e source/spatial_gym.core
pip install -e source/spatial_gym.figural
pip install -e source/spatial_gym.environmental
```

## Usage

### List Available Environments

```bash
python scripts/list_envs.py
```

### Evaluate with Random Agent

```bash
python scripts/evaluate.py --task mental_rotation --agent random --headless
```

### Evaluate with API Agent

```bash
python scripts/evaluate.py --task mental_rotation --agent api \
    --api_base_url http://localhost:8000/v1 --api_model gpt-4o
```

### K×B Parallelism

Run K scene variations with B repeats each:

```bash
python scripts/evaluate.py --task mental_rotation --num_variations 4 --num_repeats 8 --headless
```

## Adding a New Task

Each task requires exactly 3 files in its extension. Example for a figural task `my_task`:

### 1. `source/spatial_gym.figural/spatial_gym/figural/my_task/__init__.py`

```python
import gymnasium as gym
from .cfg import MyTaskEnvCfg

gym.register(
    id="SpatialGym-MyTask-v0",
    entry_point=f"{__name__}.env:MyTaskEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.cfg:MyTaskEnvCfg"},
)
```

### 2. `cfg.py` — EnvCfg + VLMEnvWrapperCfg

```python
@configclass
class MyTaskEnvCfg(BaseSpatialEnvCfg):
    """Extend with task-specific fields. Declare scene assets in InteractiveSceneCfg."""
    action_space = ...
    observation_space = ...

@dataclass
class MyTaskVLMEnvWrapperCfg(WrapperCfg):
    """Define action_set and system_prompt_template."""
    action_set: list[str] = field(default_factory=lambda: [...])
    system_prompt_template: str = "..."
```

### 3. `env.py` — Env + VLMEnvWrapper

**Env** (inherits `BaseSpatialEnv`) — must implement:
- `create_wrapper()`: factory returning `MyTaskVLMEnvWrapper`
- `_setup_scene()`: spawn assets via InteractiveSceneCfg, then `clone_environments()` + `filter_collisions()`
- `_reset_idx(env_ids)`: reset by `variation_ids`, write poses to sim, call `reset()`
- `_get_observations()`: return `{"policy": tensor}`
- `_get_rewards()`: per-env reward tensor
- `_get_dones()`: `(terminated, truncated)` tensors
- `_pre_physics_step(actions)`: store actions

**VLMEnvWrapper** (inherits `BaseVLMEnvWrapper`) — must implement:
- `parse_action(text)`: VLM text → `{"action": ...}` dict
- `format_observation(env_idx, obs)`: env obs → text prompt
- `sample_random_action(env_idx)`: random valid action string

### 4. Register in extension `__init__.py`

Add `from . import my_task` to `spatial_gym/figural/__init__.py`.

## Project Structure

```
SpatialGym_IsaacLab/
├── pyproject.toml                          # ruff/pyright config
├── README.md
├── scripts/
│   ├── evaluate.py                         # Evaluation entry (argparse + AppLauncher)
│   ├── train.py                            # Training entry (skeleton)
│   └── list_envs.py                        # List registered environments
└── source/
    ├── spatial_gym.core/                   # Core framework
    │   └── spatial_gym/core/
    │       ├── base_env.py                 # BaseSpatialEnv(DirectRLEnv)
    │       ├── base_env_cfg.py             # BaseSpatialEnvCfg — K×B parallelism
    │       ├── wrapper.py                  # BaseVLMEnvWrapper — text/image bridge
    │       ├── wrapper_cfg.py              # VLMImageCfg, WrapperCfg
    │       ├── orchestrator.py             # MultiTurnOrchestrator
    │       ├── orchestrator_cfg.py         # OrchestratorCfg
    │       ├── metrics.py                  # SGS score, epistemic ratio
    │       ├── utils.py                    # Image encoding helpers
    │       └── agents/
    │           ├── vlm_agent.py            # VLMAgent protocol, Conversation types
    │           ├── random_agent.py         # RandomProxyAgent (debug)
    │           └── api_agent.py            # APIAgent (OpenAI-compatible)
    ├── spatial_gym.figural/                # Figural tasks
    │   └── spatial_gym/figural/
    │       └── mental_rotation/            # Example task (skeleton)
    └── spatial_gym.environmental/          # Environmental tasks
        └── spatial_gym/environmental/
            └── novel_path_discovery/       # Example task (skeleton)
```
