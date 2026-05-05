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

Run from a fresh machine in this order (each step skips if already done):

```bash
sudo bash setup_system.sh    # NVIDIA driver + Vulkan loader
bash setup_isaac.sh          # Miniconda, conda env, PyTorch, Isaac Sim & Lab
sudo bash setup_display.sh   # GPU-accelerated X display + AnyDesk (remote)
```

Then download the figural USD assets:

```bash
bash setup_isaac.sh assets   # → SpatialGym_IsaacLab/assets/data/figural/
```

See [`SpatialGym_IsaacLab/assets/README.md`](SpatialGym_IsaacLab/assets/README.md)
for the asset layout, manifest format, and how to generate assets locally.

Install the three editable extensions (order matters — `core` first):

```bash
cd SpatialGym_IsaacLab
pip install -e source/spatial_gym_core
pip install -e source/spatial_gym_figural
pip install -e source/spatial_gym_environmental
```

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

### Forward Dynamics + Multiple Choice (FD-MC)

Layered on top of any opt-in task: shows the agent the initial scene + an
action label + several candidate "after" images (A/B/C/D…), and asks which
candidate shows the post-action state. State = node, action = edge — see
[`SpatialGym_IsaacLab/doc/designs/2026-05-03-dynamics-module.md`](SpatialGym_IsaacLab/doc/designs/2026-05-03-dynamics-module.md).

```bash
python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 \
    --agent random --headless \
    --num_distractors 3 \
    env.num_variations=4 env.num_repeats=4
```

To opt a new task in:

1. In `{task}/constants.py`: declare a frozen `StateNode` dataclass (e.g.
   `RotationState`). Living in `constants.py` lets env, graph, and any
   hard-negative sampler share one import site.
2. In `{task}_env.py`: override `BaseSpatialEnv.get_states / set_states /
   commit_states` to read/write the env's state buffer (defaults raise
   `NotImplementedError`). The env's `_pre_physics_step` / `_reset_idx` are
   not modified.
3. In `{task}_graph.py`: subclass `BaseTaskGraph` and implement the two
   abstract methods `edges()` and `sample_state()`. Multi-step episodes
   (`ForwardDynamicsMCCfg.path_length_range=(min, max)`) walk the path on
   the *real* env via `env.step`; envs that terminate mid-path are
   automatically dropped from metrics, so the graph never needs to model
   `next_state` or `supported_edges`.
4. Register `SpatialGym-{Task}-FD-MC-v0` with extra `task_graph_entry_point`
   / `fd_cfg_entry_point` / `vlm_cfg_entry_point` kwargs. Existing
   `{task}_env_cfg.py` is not modified.

Optionally ship a hard-negative sampler in the same graph file (e.g.
`MentalRotationNeighborDistractorSampler`) and swap via
`ForwardDynamicsMCCfg(sampler_cls=...)`. Future dynamics forms (free-form
caption, inverse, multi-step) plug in as sibling wrappers under
`source/spatial_gym_core/spatial_gym/core/dynamics/` and inherit
`BaseDynamicsEnv`.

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
      trajectory_logging.py, assets.py, agents/, scenes/, utils/
    spatial_gym_figural/spatial_gym/figural/
      mental_rotation/, active_closure/, perspective_taking/, spatial_relation/
    spatial_gym_environmental/spatial_gym/environmental/
      camera_relocalization/          (navigate to goal viewpoint)
      novel_path_discovery/           (skeleton)
```
