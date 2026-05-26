# SpatialGym

Isaac Lab extension — a multi-turn evaluation benchmark for VLM spatial reasoning.

3D spatial reasoning tasks — figural (tabletop) and environmental (navigation) —
built on Isaac Lab's Direct workflow. The agent observes images + text, emits
text actions, and the env steps until success or `max_turns`.

## Architecture

Three Isaac Lab extensions, one-way deps (`figural` / `environmental` → `core`):

```
spatial_gym.core           — base env, VLM env, orchestrator, agents, metrics
spatial_gym.figural        — tabletop tasks  (mental rotation, active closure, …)
spatial_gym.environmental  — navigation tasks
```

```
┌──────────────────────────────────────────────────────────────┐
│  scripts/evaluate.py  — AppLauncher → gym.make → Orchestrator│
└────────────────────┬─────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
 ┌──────────────┐ ┌──────────┐ ┌────────────┐
 │ Orchestrator │ │ VLMAgent │ │  Metrics   │
 │ observe→act  │ │Random/API│ │ pure-fn    │
 │  →step loop  │ │(stateless)│ │ offline OK │
 └──────┬───────┘ └────┬─────┘ └─────┬──────┘
        │ conversations │ text actions │ trajectories
        ▼              ▼              │
 ┌─────────────┐    ┌──────────────────┐
 │   VLMEnv    │───▶│  TrajectoryLog   │
 │parse_action │    │     save_run     │
 │format_obs   │    └──────────────────┘
 └──────┬──────┘
        │ tensors (actions ↓, obs+images ↑)
        ▼
 ┌──────────────────┐
 │  BaseSpatialEnv  │
 │   DirectRLEnv    │
 └──────────────────┘
```

| Module | File | Role |
|---|---|---|
| `BaseSpatialEnv` | `base_env.py` | Abstract env. K×B parallelism, DirectRLEnv |
| `BaseVLMEnv` | `vlm_env.py` | Tensor env ↔ text/image interface |
| `Orchestrator` | `orchestrator.py` | Multi-turn observe→act→step loop |
| `Metrics` | `metrics.py` | Pure-function metrics (offline-compatible) |
| `TrajectoryLog` | `trajectory_logging.py` | Saves conversations, images, metrics |
| `VLMAgent` | `agents/vlm_agent.py` | `act(conversations) → list[str]` (stateless) |
| `APIAgent` / `RandomAgent` | `agents/` | LLM / debug agents |

### Evaluation flow (`scripts/evaluate.py`)

```
1. INIT     AppLauncher → gym.make(env_cfg) → env.create_vlm_env() → Agent + Orchestrator
2. RESET    vlm_env.reset(): collect task_settings + episode_info, render initial images,
            seed conversations with [system_prompt, initial_obs]
3. LOOP ×max_turns
            agent.act(conversations) → text actions
              ├─ vlm_env.step(text): parse_action → tensor → env.step → format_observation
              ├─ append assistant reply + new obs to conversations
              └─ record TurnRecord (action, reward, done, success)
            (envs that returned done are skipped on subsequent turns)
4. METRICS  metrics.compute(trajectories) → RunMetrics (scalars + per-env)
5. SAVE     run_dir/{metadata.json, summary.json, trajectories.jsonl,
                     conversations.jsonl, per_env_metrics.jsonl, images/}
```

## Setup

Run from a fresh machine in this order (each step is idempotent):

```bash
sudo bash setup_system.sh    # NVIDIA driver + Vulkan loader
bash setup_isaac.sh          # Miniconda, conda env `spatial_gym`, PyTorch (cu128),
                             # Isaac Sim & Lab, spatial_gym_core editable + extras,
                             # and figural USD assets.
sudo bash setup_display.sh   # GPU-accelerated X display + AnyDesk (remote, optional)
```

Install the three editable extensions (order matters — `core` first; the
`extras` step of `setup_isaac.sh` already does the first line, but listing
it here keeps the install layout symmetric and lets you re-run after
editing `core`'s deps):

```bash
conda activate spatial_gym
pip install -e "SpatialGym_IsaacLab/source/spatial_gym_core[api,assets]"
pip install -e SpatialGym_IsaacLab/source/spatial_gym_figural
pip install -e SpatialGym_IsaacLab/source/spatial_gym_environmental
```

For GRPO training (optional, heavy — pulls `verl` + `vllm 0.11.0` + cascades
torch to 2.8.0). Requires `spatial_gym_core` already installed (the line above)
— train is a sibling namespace extension that imports `spatial_gym.protocol`
from `core`:

```bash
pip install -e "SpatialGym_RLTraining/source/spatial_gym_train[train,verl]"
bash setup_isaac.sh flash-attn      # prebuilt flash-attn 2.8.3 wheel (cp311 + torch2.8)
```

Version pins (torch / vllm / flash-attn / verl) + the reasoning chain + the
verification commands all live in
[`docs/training/package-versions.md`](docs/training/package-versions.md).
Re-read it before touching any of those four.

### Where dependencies live

CUDA-bound / non-PyPI installs stay in `setup_isaac.sh`; everything else lives
in `pyproject.toml` extras (`pip install -e .[<extras>]`):

| Package (→ `pyproject.toml`) | Extras |
|---|---|
| [`spatial_gym_core`](SpatialGym_IsaacLab/source/spatial_gym_core/pyproject.toml) | `api` (anthropic, openai) · `assets` (objaverse, huggingface_hub, trimesh) · `dev` |
| `spatial_gym_figural` / `_environmental` | — (depend on `core`) |
| [`spatial_gym_train`](SpatialGym_RLTraining/source/spatial_gym_train/pyproject.toml) | `train` (hydra, omegaconf, `vllm==0.11.0`) · `verl` (pinned git URL) · `dev`. `flash-attn` is opt-in via `setup_isaac.sh flash-attn` — not in extras (PyPI build needs nvcc). |

### Sub-commands of `setup_isaac.sh`

Skip ahead by running individual steps:

```bash
bash setup_isaac.sh install-conda    # Miniconda only
bash setup_isaac.sh binary           # Isaac Sim binary
bash setup_isaac.sh isaacsim-pip     # Conda env + PyTorch + Isaac Sim pip
bash setup_isaac.sh isaaclab         # Clone + install Isaac Lab
bash setup_isaac.sh extras           # spatial_gym_core[api,assets]
bash setup_isaac.sh assets           # Download figural USD assets
bash setup_isaac.sh flash-attn       # flash-attn 2.8.3 prebuilt wheel (training only)
bash setup_isaac.sh verify           # Smoke-import Isaac Sim + PyTorch
```

See [`SpatialGym_IsaacLab/assets/README.md`](SpatialGym_IsaacLab/assets/README.md)
for asset layout, manifests, and local generation.

## Usage

All commands run from `SpatialGym_IsaacLab/`.

```bash
python scripts/list_envs.py                              # list registered envs

python scripts/evaluate.py \
    --task SpatialGym-MentalRotation-v0 \
    --agent api \                                        # random | api
    --headless \                                         # omit for GUI
    --save_trajectories --log_dir logs/ --log_image_envs 2 \
    agent.model=gpt-4o \                                 # claude-sonnet-4-6 | gemini-3.1-pro-preview
    env.num_variations=4 env.num_repeats=8 \             # K×B = 32 envs
    env.manifest=assets/data/figural/manifest.json
```

All env / agent fields are overridable via Hydra-style CLI: `env.xxx=val`,
`agent.xxx=val` (e.g. `env.difficulty=3`, `agent.temperature=0.5`).

### Dynamics evaluation

Probes whether a VLM understands state transitions, layered on top of any
opt-in task. Two forms shipped:

- **Forward Dynamics + MC (FD-MC)** — show INITIAL image + ACTION text + `D+1`
  candidate "after" images; pick the one matching the action.
- **Inverse Dynamics + MC (ID-MC)** — show INITIAL + FINAL images + `D+1`
  candidate ACTION sequences; pick the sequence that produces FINAL.

State = node, action = edge. Each opt-in task ships one `{task}_graph.py`
declaring its `(state, action)` topology; live state I/O lives on the env
(`BaseSpatialEnv.{get,set,commit}_states`). New dynamics forms plug in as
sibling wrappers under `core/dynamics/` with zero task-side changes.

```bash
python scripts/run_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 \         # or -ID-MC-v0
    --agent random --headless \
    --num_distractors 3 --path_length 1 1 \
    env.num_variations=4 env.num_repeats=4
```

`core/dynamics/`:

| Path | Contains |
|---|---|
| `base.py` | Form-agnostic primitives: `StateNode`, `ActionEdge`, `ActionPath`, `BaseTaskGraph`, `BaseDynamicsEnv` |
| `mc/` | Shared MC scaffolding: payloads (`ForwardMCQuestion`, `InverseMCQuestion`), samplers (state + path), `parse_letter`, and `BaseDynamicsMCEnv / Metrics / VLMEnv` |
| `forward_mc/` | FD-MC: `ForwardDynamicsMCEnv` (sim) + `VLMForwardDynamicsMCEnv` (VLM) + `ForwardDynamicsMCMetrics` — thin shells on the `mc/` bases |
| `inverse_mc/` | ID-MC: same shape, mirrored from FD |

Per-task opt-in (`{task}_env_cfg.py` is not modified):

| File | Adds |
|---|---|
| `{task}/constants.py` | `frozen StateNode` dataclass (e.g. `RotationState`) |
| `{task}_env.py` | Override `get_states / set_states / commit_states` |
| `{task}_graph.py` | `BaseTaskGraph.sample_state` / `sample_action`; optional hard-negative sampler |
| `__init__.py` | `gym.register("SpatialGym-{Task}-{FD,ID}-MC-v0", task_graph_entry_point=..., dyn_cfg_entry_point=..., dyn_env_entry_point=..., vlm_cfg_entry_point=..., vlm_env_entry_point=...)` |

Multi-step paths (`path_length_range=(min, max)`) walk on the *real* env via
`env.step`; envs that terminate or hit `info["action_failed"]` mid-rollout
are *retried* up to `MAX_RESAMPLES` attempts (class constant on
`BaseDynamicsMCEnv`) before being marked invalid and masked out by the
orchestrator before turn 0.

### Offline analysis

`scripts/analyze.py` is standalone — no Isaac Lab / `spatial_gym` imports needed.

```bash
python scripts/analyze.py summarize  logs/.../run_xxx       # success rate, reward, ...
python scripts/analyze.py report     logs/.../run_xxx       # → run_dir/report.md
python scripts/analyze.py compare    logs/.../run_a logs/.../run_b
```

## Tasks

| Gym ID | Task | Key config |
|---|---|---|
| `SpatialGym-MentalRotation-v0` | Rotate object to a goal orientation via discrete axis-aligned commands. | `env.difficulty` (1/2/3), `env.rotation_step_deg` (30°), `env.success_threshold_deg` (15°) |
| `SpatialGym-ActiveClosure-v0` | Identify a partially-hidden voxelised object by category; switch viewpoints, reveal voxels, finalise. | `env.difficulty` (40/60/80% removal), `env.reveal_fraction` (0.1) |
| `SpatialGym-PerspectiveTaking-v0` | Orbit a camera to match a goal viewpoint on a discrete `(az, el)` grid. | `env.difficulty` (1/2/3), `env.step_deg` |
| `SpatialGym-SpatialRelation-v0` | Place objects on a grid to satisfy spatial-relation constraints in natural language. | `env.difficulty` (1/2/3), `env.grid_size` |
| `SpatialGym-CameraRelocalization-v0` | Navigate an indoor scene on a discrete grid (4 cardinal yaws, 90° turns) to match a goal viewpoint. | `env.difficulty` (1/2/3), `env.move_step` (0.5m), `env.manifest` (single-dataset) |

Mental Rotation works out of the box on built-in primitives. The other figural tasks
need the figural USD pack (`bash setup_isaac.sh assets`); Camera Relocalization needs
the preprocessed nav scenes (`bash assets/download.sh camera_relocalization` —
see [`assets/utils/generators/environmental/camera_relocalization/README.md`](SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/README.md)).

## Adding a new task

Each task = 3 files under its extension (e.g. `spatial_gym/figural/my_task/`):

| File | Contains |
|---|---|
| `__init__.py` | `gym.register(id="SpatialGym-MyTask-v0", ...)` |
| `my_task_env_cfg.py` | `MyTaskSceneCfg`, `MyTaskEnvCfg`, `MyTaskVLMEnvCfg` |
| `my_task_env.py` | `MyTaskEnv(BaseSpatialEnv)`, `MyTaskVLMEnv(BaseVLMEnv)` |

Plus `from . import my_task` in the extension's `__init__.py`.

**Env** (`BaseSpatialEnv`): implement `create_vlm_env`, `_setup_scene`,
`_reset_idx`, `_get_observations`, `_get_rewards`, `_get_dones`,
`_pre_physics_step`.

**VLMEnv** (`BaseVLMEnv`): implement `parse_action(text, env_idx)`,
`format_observation(env_idx, info)`, `sample_random_action(env_idx)`.

`BaseVLMEnv` reserves tensor index 0 for `NOOP` (used as the `null_action`
filler for finished envs and the parse-failure fallback). Tasks never declare
`noop` themselves. The `extras` list (length `action_space - 1`) fills tensor
columns after the action index.

Optionally subclass `BaseTaskMetrics` and override `create_metrics()` /
`episode_info()` for task-specific metrics.

## Project layout

```
SpatialGym_IsaacLab/
  assets/                             ← USD data + generators (see assets/README.md)
  scripts/                            ← evaluate.py, list_envs.py, analyze.py
  tests/                              ← per-task smoke tests + USD inspection
  source/
    spatial_gym_core/spatial_gym/core/
      base_env.py, vlm_env.py, orchestrator.py, metrics.py,
      trajectory_logging.py, assets.py, agents/, dynamics/, scenes/, utils/
    spatial_gym_figural/spatial_gym/figural/
      mental_rotation/, active_closure/, perspective_taking/, spatial_relation/
    spatial_gym_environmental/spatial_gym/environmental/
      camera_relocalization/          (navigate to goal viewpoint)
      novel_path_discovery/           (skeleton)
```
