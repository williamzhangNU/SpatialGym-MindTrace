# SpatialGym

Isaac Lab extension for VLM spatial reasoning benchmark and GRPO training.

## Overview

SpatialGym provides 3D spatial reasoning tasks for evaluating and training Vision-Language Models (VLMs). Built on Isaac Lab's Direct workflow, it supports:

- **Figural-scale tasks** (tabletop): mental rotation, mental folding, visual closure, etc.
- **Environmental-scale tasks** (navigation): novel path discovery, dynamic replanning, etc.
- **Two modes**: Evaluation (multi-turn VLM interaction) and Training (GRPO rollout generation)

## Architecture

Three Isaac Lab extensions with one-way dependencies:

```
spatial_gym.core          — base env, VLM env, orchestrator, agents, metrics, logging
spatial_gym.figural       — figural-scale tasks (depends on core)
spatial_gym.environmental — environmental-scale tasks (depends on core)
```

### Module Overview

```
┌─────────────────────────────────────────────────────────────┐
│  scripts/evaluate.py                                        │
│  Entry point: AppLauncher → gym.make() → Orchestrator.run() │
└──────────────────────────┬──────────────────────────────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
   ┌──────────────┐ ┌────────────┐ ┌──────────────┐
   │ Orchestrator  │ │  VLMAgent  │ │   Metrics    │
   │ observe→act   │ │ Random/API │ │ compute() →  │
   │  →step loop   │ │ (stateless)│ │ RunMetrics   │
   └──────┬────────┘ └─────┬──────┘ └──────────────┘
          │                │                ▲
          │ conversations  │ text actions   │ trajectories
          │ (text+images)  │                │
          ▼                ▼                │
   ┌─────────────┐      ┌──────────────────┐
   │   VLMEnv    │─────▶│  TrajectoryLog   │
   │ parse_action │      │  save_run()      │
   │ format_obs   │      └──────────────────┘
   └──────┬──────┘
          │ tensors (actions ↓, obs+images ↑)
          ▼
   ┌──────────────────┐
   │  BaseSpatialEnv  │
   │  DirectRLEnv     │
   │  (tensor I/O)    │
   └──────────────────┘
```

| Module | File | Role |
|--------|------|------|
| **BaseSpatialEnv** | `base_env.py` | Abstract env base. K×B parallelism, DirectRLEnv workflow |
| **BaseVLMEnv** | `vlm_env.py` | Wraps tensor env with text/image interface for LLMs |
| **Orchestrator** | `orchestrator.py` | Multi-turn observe→act→step loop, conversation management |
| **Metrics** | `metrics.py` | Pure-function metrics (no env dependency, offline-compatible) |
| **TrajectoryLog** | `trajectory_logging.py` | Saves runs: conversations, images, metrics to disk |
| **Assets** | `assets.py` | Manifest loading, USD path resolution |
| **VLMAgent** | `agents/vlm_agent.py` | Protocol: `act(conversations) → list[str]` (stateless) |
| **APIAgent** | `agents/api_agent.py` | LLM agent with parallel inference (OpenAI/Anthropic/Gemini) |
| **RandomAgent** | `agents/random_agent.py` | Debug agent sampling random valid actions |
| **Providers** | `agents/providers/` | Auto-resolved LLM SDK routing by model name prefix |

### Evaluation Workflow

```
evaluate.py
│
├─ 1. INIT
│  ├─ AppLauncher (before omni.* imports)
│  ├─ gym.make(env_cfg) → BaseSpatialEnv
│  ├─ env.create_vlm_env() → BaseVLMEnv
│  └─ Agent + Orchestrator created
│
├─ 2. RESET
│  ├─ vlm_env.reset() → env._reset_idx()
│  ├─ Collect task_settings (env cfg) + episode_info (ground truth)
│  ├─ Capture initial images, format text observations
│  └─ Build conversations: [system_prompt, initial_obs]
│
├─ 3. MULTI-TURN LOOP (×max_turns)
│  ├─ Filter active envs (skip done ones)
│  ├─ agent.act(conversations) → text actions
│  ├─ vlm_env.step(text_actions)
│  │  ├─ parse_action(text, env_idx): → {"action": name, "extras": [...]}
│  │  ├─ env.step(): physics + render
│  │  └─ format_observation(): tensor → text + images
│  ├─ Update conversations (assistant reply + new obs)
│  └─ Record TurnRecord (action, reward, done, success)
│
├─ 4. METRICS
│  └─ metrics.compute(trajectories) → RunMetrics
│     ├─ scalars: avg_reward, success_rate, ...
│     └─ per_env: task-specific details
│
└─ 5. SAVE (if enabled)
   └─ save_run() → run_dir/
      ├─ metadata.json, summary.json
      ├─ trajectories.jsonl, conversations.jsonl
      ├─ per_env_metrics.jsonl
      └─ images/
```

## Setup

### Environment Setup

Three setup scripts are provided in the repo root (run in order if starting from a fresh machine):

```bash
sudo bash setup_system.sh   # NVIDIA driver + Vulkan loader
bash setup_isaac.sh          # Miniconda, conda env, PyTorch, Isaac Sim & Lab
sudo bash setup_display.sh   # GPU-accelerated X display + AnyDesk (for remote)
```

### Download Assets

Downloads figural USD assets from HuggingFace, extracts archives, and generates manifest files:

```bash
bash setup_isaac.sh assets
```

### Install Extensions

Requires Isaac Lab (Isaac Sim 5.0.0+). Install all three extensions in editable mode:

```bash
cd SpatialGym_IsaacLab

# Install extensions (order matters: core first)
pip install -e source/spatial_gym_core
pip install -e source/spatial_gym_figural
pip install -e source/spatial_gym_environmental
```

## Usage

All commands below run from `SpatialGym_IsaacLab/`.

```bash
# List registered environments
python scripts/list_envs.py

# General evaluation command
python scripts/evaluate.py \
    --task SpatialGym-MentalRotation-v0 \
    --agent api \                                     # random | api
    --headless \                                      # omit for GUI display
    --save_trajectories \                             # enable trajectory logging
    --log_dir logs/ \                                 # output directory
    --log_image_envs 2 \                              # save images for first N envs
    agent.model=gpt-4o \                              # claude-sonnet-4-6 | gemini-3.1-pro-preview
    env.num_variations=4 \                            # K in K×B parallelism (4×8 = 32 envs)
    env.num_repeats=8 \                               # B repeats per variation
    env.manifest=assets/data/figural/manifest.json    # path relative to CWD or absolute

# All env/agent config overridable via Hydra-style CLI:
#   env.xxx=val  → EnvCfg fields (e.g. env.difficulty=3, env.max_episode_steps=30)
#   agent.xxx=val → AgentCfg fields (e.g. agent.temperature=0.5)
```


### Offline Analysis

`scripts/analyze.py` works standalone — no Isaac Lab or `spatial_gym` imports needed.

```bash
# Print summary statistics (success rate, avg reward, turns, ...)
python scripts/analyze.py summarize logs/.../run_20260320_143025

# Generate a Markdown report (metadata, metrics, per-env results, conversations with images)
python scripts/analyze.py report logs/.../run_20260320_143025          # → run_dir/report.md
python scripts/analyze.py report logs/.../run_20260320_143025 -o out.md

# Side-by-side comparison of multiple runs (e.g. different models)
python scripts/analyze.py compare logs/.../run_1 logs/.../run_2
```


## Tasks

### Mental Rotation (`SpatialGym-MentalRotation-v0`)

Rotate a 3D object to match a goal orientation via discrete axis-aligned rotation commands (`+x`, `-z 3`, `done`). Each step costs 1; minimize total cost to reach the target pose.

**Data:** Primitive shapes (cone, cuboid, cylinder, capsule, sphere) by default — no download needed. For custom USD assets, set `env.manifest`.

**Key config:** `env.difficulty` (1/2/3), `env.rotation_step_deg` (default 30), `env.success_threshold_deg` (default 15)

```bash
--task SpatialGym-MentalRotation-v0 env.difficulty=2
```

### Active Closure (`SpatialGym-ActiveClosure-v0`)

Identify a partially-hidden voxelized 3D object by category. Voxels are randomly hidden at reset; the agent can switch viewpoints (`view 3`), reveal more voxels (`reveal`), or finalize a guess (`done A`).

**Data:** Requires voxelized USD assets. Download via `bash setup_isaac.sh assets`. To voxelize custom meshes:

```bash
python assets/utils/generate_asset.py voxelize --input mesh.usd --output voxel.usd --resolution 32
python assets/utils/generate_asset.py voxelize --input ./meshes/ --output ./voxels/ --workers 4
```

**Key config:** `env.difficulty` (1/2/3 → 40%/60%/80% removal), `env.reveal_fraction` (default 0.1)

```bash
--task SpatialGym-ActiveClosure-v0 env.difficulty=2 env.manifest=assets/data/figural/manifest.json
```


## Adding a New Task

Each task needs 3 files under its extension (e.g. `spatial_gym/figural/my_task/`):

| File | Contains |
|------|----------|
| `__init__.py` | `gym.register(id="SpatialGym-MyTask-v0", ...)` |
| `my_task_env_cfg.py` | `MyTaskSceneCfg`, `MyTaskEnvCfg`, `MyTaskVLMEnvCfg` |
| `my_task_env.py` | `MyTaskEnv(BaseSpatialEnv)`, `MyTaskVLMEnv(BaseVLMEnv)` |

Plus add `from . import my_task` to the extension's `__init__.py`.

**Env** (inherits `BaseSpatialEnv`) — must implement:
- `create_vlm_env()` — factory returning `MyTaskVLMEnv`
- `_setup_scene()` — call `clone_environments()` + `filter_collisions()`
- `_reset_idx(env_ids)` — reset by `variation_ids`, call `reset()` after writing poses
- `_get_observations()` — return `{"policy": tensor, "image": tensor}`
- `_get_rewards()` — per-env reward tensor
- `_get_dones()` — `(terminated, truncated)` tensors
- `_pre_physics_step(actions)` — store actions

**VLMEnv** (inherits `BaseVLMEnv`) — must implement:
- `parse_action(text, env_idx)` — VLM text → `{"action": name | None, "extras": [...]}` (``None`` signals parse failure; base falls back to the hidden noop)
- `format_observation(env_idx, info)` — env info → text prompt (with `<IMAGE>` placeholders)
- `sample_random_action(env_idx)` — random valid action string

The ``extras`` list (length ``action_space - 1``) fills tensor columns after the action index. Tasks never declare ``noop``; ``BaseVLMEnv`` prepends it at index 0 and uses it as both the ``null_action`` filler and the parse-failure fallback.

**Optionally**: subclass `BaseTaskMetrics` and override `create_metrics()` / `episode_info()` for task-specific metrics.

## Project Structure

Under `SpatialGym_IsaacLab/`:

```
assets/
│   ├── README.md                          # Asset setup, manifest format, path resolution
│   ├── data/                               # USD/mesh data (gitignored)
│   │   ├── common/                         # shared (ground, light, etc.)
│   │   ├── figural/                        # figural task assets + textures
│   │   └── environmental/                  # environmental task assets
│   └── utils/                              # manifest generation scripts
scripts/
│   ├── evaluate.py                         # Evaluation entry point
│   ├── train.py                            # Training entry point (skeleton)
│   ├── analyze.py                          # Offline run analysis (no Isaac Lab dep)
│   ├── list_envs.py                        # List registered environments
│   ├── templates/                          # Script templates
│   └── debug/                              # Debug/visualization scripts
source/
    ├── spatial_gym_core/
    │   └── spatial_gym/core/
    │       ├── base_env.py                 # BaseSpatialEnv(DirectRLEnv)
    │       ├── base_env_cfg.py             # BaseSpatialSceneCfg, BaseSpatialEnvCfg
    │       ├── vlm_env.py                  # BaseVLMEnv — text/image ↔ tensor
    │       ├── vlm_env_cfg.py              # VLMEnvCfg (action_set, system_prompt)
    │       ├── orchestrator.py             # MultiTurnOrchestrator
    │       ├── orchestrator_cfg.py         # OrchestratorCfg
    │       ├── metrics.py                  # BaseTaskMetrics, RunMetrics, TurnRecord
    │       ├── trajectory_logging.py       # save_run() — conversations, images, metrics
    │       ├── assets.py                   # AssetEntry, load_manifest
    │       ├── utils/
    │       │   ├── seed.py                 # Deterministic seed derivation
    │       │   ├── rotation.py             # Quaternion utilities
    │       │   └── visualization.py        # Debug visualization helpers
    │       └── agents/
    │           ├── vlm_agent.py            # VLMAgent protocol, Message, Conversation
    │           ├── random_agent.py         # RandomProxyAgent
    │           ├── api_agent.py            # APIAgent (parallel LLM calls)
    │           ├── providers/              # LLM provider registry
    │           │   ├── openai_provider.py  # OpenAI/Gemini/OpenRouter
    │           │   └── anthropic_provider.py
    │           └── utils/
    │               └── image.py            # Base64 image encoding
    ├── spatial_gym_figural/
    │   └── spatial_gym/figural/
    │       ├── mental_rotation/            # Mental rotation task
    │       └── active_closure/             # Active closure task
    └── spatial_gym_environmental/
        └── spatial_gym/environmental/
            └── novel_path_discovery/       # Novel path discovery (skeleton)
```
