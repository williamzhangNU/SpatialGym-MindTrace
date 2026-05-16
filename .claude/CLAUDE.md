# CLAUDE.md

## Project

SpatialGym — Isaac Lab extension for VLM spatial reasoning benchmark + GRPO training. Direct workflow only (not Manager-based).

## Architecture

Three extensions: `spatial_gym_core` (base env, VLM env, orchestrator, agents, metrics), `spatial_gym_figural` (tabletop tasks), `spatial_gym_environmental` (navigation tasks). Dependencies: figural → core, environmental → core, never cross.

Each task = 3 files: `__init__.py` (gym register), `{task}_env_cfg.py` (SceneCfg + EnvCfg + VLMEnvCfg), `{task}_env.py` (Env + VLMEnv).

## Code Standards

- **Simple, short, clear, concise** — prefer the minimal implementation that solves the problem well; avoid redundancy, unnecessary abstraction, and overly large files
- **Modular over monolithic** — split code by responsibility; if a piece of code is likely to be reused across modules, place it under `spatial_gym_core/` instead of keeping it local to a single feature
- **All config/data structures are dataclasses** — use `@configclass` for env configs, and `@dataclass` for wrapper/agent/orchestrator configs
- **Type annotations on every function signature** — avoid `Any` unless it is truly unavoidable
- **No Manager-based workflow** — all envs must inherit from `DirectRLEnv` via `BaseSpatialEnv`
- **No VLM logic inside env** — envs should only handle tensors (the obs dict may contain an `"image"` tensor from a camera); text↔tensor mapping belongs in the VLM env layer
- **Strict config boundaries** — `EnvCfg`, `VLMEnvCfg`, `AgentCfg`, and `OrchestratorCfg` must remain independent; never nest one config inside another

## Comments

- **Concise by default; verbose for base classes & public APIs** — terse one-liners for trivial/private methods; full Google-style docstrings (`Args:`/`Returns:`/`Raises:`) for base classes, public APIs, and complex functions
- **Why, not what** — code + type hints show what; comment only non-obvious constraints, invariants, workarounds, or surprising behavior
- **Declare side effects, preconditions, and justify magic numbers** — mutating functions must say so; e.g. `MAX_RESAMPLES = 20  # empirical, ~3σ of rollout variance`
- **No commented-out code; no restating-the-code comments** — git keeps history; well-named code needs no `# increment counter`

## Naming

- Scene config: `{Task}SceneCfg(BaseSpatialSceneCfg)` — declares scene assets (ground/light inherited)
- Env class: `{Task}Env(BaseSpatialEnv)` — e.g. `MentalRotationEnv`
- Env config: `{Task}EnvCfg(BaseSpatialEnvCfg)` — sets `scene: {Task}SceneCfg`
- VLM env: `{Task}VLMEnv(BaseVLMEnv)`
- VLM env config: `{Task}VLMEnvCfg(VLMEnvCfg)`
- Gym ID: `"SpatialGym-{TaskName}-v0"`

## K×B Parallelism

`num_envs = num_variations (K) × num_repeats (B)`. Variation assignment: `_variation_ids = env_id // B`. Set in `BaseSpatialEnvCfg.__post_init__`. All assets declared before `sim.reset()`.

## Key Patterns

- **VLM env factory**: each env exposes `create_vlm_env() → BaseVLMEnv` so entry scripts need zero task-specific imports
- **Agent protocol**: `VLMAgent.act(conversations: list[Conversation]) → list[str]` — stateless, conversation history maintained by orchestrator
- **Conversation**: `list[Message]`, where `Message = {role, content: list[MessageContent]}`, `MessageContent = {type: "text"|"image", text?, image?}`
- **Entry scripts**: `argparse + AppLauncher` — AppLauncher must init before any `omni.*` imports
- **Hydra-style config**: `@hydra_task_config(task, agent_entry_point)` from `isaaclab_tasks.utils.hydra` resolves EnvCfg + AgentCfg from gym registry entry points, applies CLI overrides (`env.xxx=val`, `agent.xxx=val`)

## Coding Preferences

- Prefer `@dataclass` for structured input/output types (not just configs) — improves readability, enables type checking, and keeps interfaces explicit
- Prefer `hydra_task_config` from `isaaclab_tasks.utils.hydra` for config management in entry scripts — resolves configs post-AppLauncher init, supports `env.xxx`/`agent.xxx` CLI overrides
- Prefer `InteractiveScene` for scene setup — declare assets as fields in `InteractiveSceneCfg`, access via `scene["name"]`
- Prim paths: absolute (`/World/...`) for shared prims; `{ENV_REGEX_NS}/...` for per-env cloned prims
- Late spawning in `_setup_scene()`: call `clone_environments()` then `filter_collisions()`
- Set `replicate_physics=False` when using `MultiAssetSpawnerCfg` or `MultiUsdFileCfg`
- After `write_root_pose_to_sim` + `write_root_velocity_to_sim`, always call `reset()` to flush buffers
- State must be in world frame — add `env_origins` for per-env offsets
- Prefer static collider (no `rigid_props`) for decorative geometry; use kinematic rigid body only when tensor API access is needed
- Use `f"{__name__}:ClassName"` in `gym.register()` — never hardcode module paths

## Isaac Lab Reference Docs

See `doc/references/INDEX.md` for summaries and links to all Isaac Lab API reference files (scene setup, asset spawning, rigid object state, gym registration, wrappers, static colliders). Read the index first, then open only the file you need.

## Don'ts

- Don't create separate CSS/JS files — not a web project
- Don't add Hydra as a dependency — use `isaaclab_tasks.utils.hydra.hydra_task_config` instead
- Don't put rendering/prompt logic in env classes
- Don't nest AgentCfg or VLMEnvCfg inside OrchestratorCfg
- Don't use Manager-based workflow or ManagerTermCfg
- Don't dynamically create prims after `sim.reset()`
- Don't import `omni.*` before AppLauncher initialization in entry scripts

## Maintenance

- Update `README.md` when changes affect setup, usage, CLI, or features. Keep it concise and user-focused.
- Run relevant tests/linters after code changes.
- Prefer small, focused edits that keep docs in sync with code.

## File Layout Reference

```
source/spatial_gym_core/spatial_gym/core/
  __init__.py, base_env.py, base_env_cfg.py, vlm_env.py, vlm_env_cfg.py,
  assets.py, orchestrator.py, orchestrator_cfg.py, metrics.py, trajectory_logging.py,
  scenes/{__init__.py, studio_booth.py, grid_scene.py},
  utils/{__init__.py, seed.py, visualization.py, rotation.py},
  agents/{__init__.py, vlm_agent.py, random_agent.py, api_agent.py}

source/spatial_gym_figural/spatial_gym/figural/
  __init__.py
  {task}/__init__.py, {task}_env_cfg.py, {task}_env.py    # per task

source/spatial_gym_environmental/spatial_gym/environmental/
  __init__.py
  {task}/__init__.py, {task}_env_cfg.py, {task}_env.py    # per task
```
