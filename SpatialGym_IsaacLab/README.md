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
spatial_gym.core          — base env, VLM env, orchestrator, agents, metrics
spatial_gym.figural       — figural-scale tasks (depends on core)
spatial_gym.environmental — environmental-scale tasks (depends on core)
```

### Data Flow

```
DirectRLEnv (tensor actions/obs)
    → BaseVLMEnv (text/image ↔ tensor translation)
        → MultiTurnOrchestrator (observe → act → step loop)
            → VLMAgent (RandomProxyAgent | APIAgent)
```

## Setup

Requires Isaac Lab (Isaac Sim 4.5+). Install all three extensions in editable mode:

```bash
cd SpatialGym_IsaacLab

# Install extensions (order matters: core first)
pip install -e source/spatial_gym_core
pip install -e source/spatial_gym_figural
pip install -e source/spatial_gym_environmental
```

## Usage

### List Available Environments

```bash
python scripts/list_envs.py
```

### Evaluate with Random Agent

```bash
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless
```

### Evaluate with API Agent

```bash
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent api \
    agent.base_url=http://localhost:8000/v1 agent.model=gpt-4o
```

### K×B Parallelism

Run K scene variations with B repeats each:

```bash
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --headless \
    env.num_variations=4 env.num_repeats=8
```

### Analyze Runs

No Isaac Lab dependency — works standalone:

```bash
python scripts/analyze.py summarize logs/SpatialGym-MentalRotation-v0/random/run_20260320_143025
python scripts/analyze.py report logs/.../run_20260320_143025
python scripts/analyze.py compare logs/.../run_1 logs/.../run_2
```

### Asset Path Configuration

Assets are auto-detected at `SpatialGym_IsaacLab/assets/data/`. Override via env var or Hydra-style CLI:

```bash
# Environment variable
export SPATIAL_GYM_ASSETS_DIR=/data/spatial_gym_assets

# Or per-run via CLI
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 \
    env.assets_dir=/data/spatial_gym_assets
```

See [assets/README.md](assets/README.md) for manifest format and directory layout.

## Adding a New Task

Each task requires exactly 3 files in its extension. Example for a figural task `my_task`:

### 1. Register task

`source/spatial_gym_figural/spatial_gym/figural/my_task/__init__.py`

```python
import gymnasium as gym
from .my_task_env_cfg import MyTaskEnvCfg

gym.register(
    id="SpatialGym-MyTask-v0",
    entry_point=f"{__name__}.my_task_env:MyTaskEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.my_task_env_cfg:MyTaskEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
```

### 2. Define configs

`source/spatial_gym_figural/spatial_gym/figural/my_task/my_task_env_cfg.py`

```python
@configclass
class MyTaskSceneCfg(BaseSpatialSceneCfg):
    """Inherits ground + light. Add task-specific assets here."""
    # e.g. per-env rigid object: cube = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Cube", ...)

@configclass
class MyTaskEnvCfg(BaseSpatialEnvCfg):
    """Extend with task-specific fields."""
    action_space = ...
    observation_space = ...
    scene: MyTaskSceneCfg = MyTaskSceneCfg(
        num_envs=1,
        env_spacing=4.0,
        replicate_physics=True,  # set False if envs have different assets
    )

@dataclass
class MyTaskVLMEnvCfg(VLMEnvCfg):
    """Define action_set and system_prompt_template."""
    action_set: list[str] = field(default_factory=lambda: [...])
    system_prompt_template: str = "..."
```

### 3. Implement env and VLM env

`source/spatial_gym_figural/spatial_gym/figural/my_task/my_task_env.py`

**Env** (inherits `BaseSpatialEnv`) — must implement:
- `create_vlm_env()`: factory returning `MyTaskVLMEnv`
- `_setup_scene()`: only for late-spawned prims; scene assets go in `MyTaskSceneCfg`. Call `clone_environments()` + `filter_collisions()`
- `_reset_idx(env_ids)`: reset by `variation_ids`, write poses to sim, call `reset()`
- `_get_observations()`: return `{"policy": tensor}`
- `_get_rewards()`: per-env reward tensor
- `_get_dones()`: `(terminated, truncated)` tensors
- `_pre_physics_step(actions)`: store actions

**VLMEnv** (inherits `BaseVLMEnv`) — bridges the tensor env with VLM text/image I/O. Must implement:
- `parse_action(text)`: VLM text → `{"action": ...}` dict
- `format_observation(env_idx, info)`: env info → text prompt
- `sample_random_action(env_idx)`: random valid action string

### 4. Register in extension `__init__.py`

Add `from . import my_task` to `spatial_gym/figural/__init__.py`.

## Project Structure

```
SpatialGym_IsaacLab/
├── pyproject.toml                          # ruff/pyright config
├── README.md
├── assets/                                 # Asset management
│   ├── README.md                           # Manifest format, path setup
│   ├── data/                               # USD/mesh data (gitignored)
│   │   ├── common/                         # shared (ground, light, etc.)
│   │   ├── figural/                        # figural task assets
│   │   └── environmental/                  # environmental task assets
│   └── utils/                              # Manifest generation scripts
├── scripts/
│   ├── evaluate.py                         # Evaluation entry (Hydra-style config)
│   ├── train.py                            # Training entry (skeleton)
│   ├── analyze.py                          # Run analysis (no Isaac Lab dependency)
│   └── list_envs.py                        # List registered environments
└── source/
    ├── spatial_gym_core/                   # Core framework
    │   └── spatial_gym/core/
    │       ├── base_env.py                 # BaseSpatialEnv(DirectRLEnv)
    │       ├── base_env_cfg.py             # BaseSpatialSceneCfg, BaseSpatialEnvCfg
    │       ├── vlm_env.py                  # BaseVLMEnv — text/image wrapper
    │       ├── vlm_env_cfg.py              # VLMImageCfg, VLMEnvCfg
    │       ├── assets.py                   # AssetEntry, load_manifest
    │       ├── orchestrator.py             # MultiTurnOrchestrator
    │       ├── orchestrator_cfg.py         # OrchestratorCfg
    │       ├── metrics.py                  # Reward/success metrics
    │       ├── utils/                      # seed derivation, visualization
    │       └── agents/
    │           ├── vlm_agent.py            # VLMAgent protocol, Conversation types
    │           ├── random_agent.py         # RandomProxyAgent (debug)
    │           └── api_agent.py            # APIAgent (OpenAI-compatible)
    ├── spatial_gym_figural/                # Figural tasks
    │   └── spatial_gym/figural/
    │       └── mental_rotation/            # Mental rotation task
    └── spatial_gym_environmental/          # Environmental tasks
        └── spatial_gym/environmental/
            └── novel_path_discovery/       # Example task (skeleton)
```
