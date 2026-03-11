# CLAUDE.md

## Project

SpatialGym — Isaac Lab extension for VLM spatial reasoning benchmark + GRPO training. Direct workflow only.

## Architecture

Three extensions: `spatial_gym.core` (base env, wrapper, orchestrator, agents, metrics), `spatial_gym.figural` (tabletop tasks), `spatial_gym.environmental` (navigation tasks). Dependencies: figural → core, environmental → core, never cross.

Each task = 3 files: `__init__.py` (gym register), `cfg.py` (EnvCfg + WrapperCfg), `env.py` (Env + TaskWrapper).

## Rules

- Use `@configclass` for env configs, plain `@dataclass` for wrapper/agent/orchestrator configs
- Type annotations on every function signature — no `Any` unless unavoidable
- Google-style docstrings; one-liner for trivial methods, full for public API
- All envs inherit `DirectRLEnv` via `BaseSpatialEnv` — no Manager-based workflow
- Env handles only tensors; text↔tensor mapping lives in wrapper
- Config boundaries are strict: EnvCfg, WrapperCfg, AgentCfg, OrchestratorCfg never nest

## Naming

- `{Task}Env(BaseSpatialEnv)`, `{Task}EnvCfg(BaseSpatialEnvCfg)`
- `{Task}Wrapper(BaseVLMWrapper)`, `{Task}WrapperCfg(WrapperCfg)`
- Gym ID: `"SpatialGym-{TaskName}-v0"`

## Parallelism

`num_envs = K × B` (variations × repeats). `_variation_ids = env_id // B`. All assets declared before `sim.reset()`.

## Key Patterns

- **Wrapper factory**: env exposes `create_wrapper() → BaseVLMWrapper` — entry scripts need zero task-specific imports
- **Agent protocol**: `VLMAgent.act(conversations) → list[str]` — stateless, orchestrator maintains history
- **Conversation**: `list[Message]` → `{role, content: list[{type, text?, image?}]}`
- **Entry scripts**: `AppLauncher` must init before any `omni.*` imports

## Coding Preferences

- Prefer `@dataclass` for structured input/output types (not just configs) — improves readability, enables type checking, and keeps interfaces explicit
- Prefer Hydra for config management in entry scripts — consistent with Isaac Lab project style
- Prefer `InteractiveScene` for scene setup — declare assets as fields in `InteractiveSceneCfg`, access via `scene["name"]`
- Prim paths: absolute (`/World/...`) for shared prims; `{ENV_REGEX_NS}/...` for per-env cloned prims
- Late spawning in `_setup_scene()`: call `clone_environments()` then `filter_collisions()`
- Set `replicate_physics=False` when using `MultiAssetSpawnerCfg` or `MultiUsdFileCfg`
- Use `RigidObjectCollectionCfg` for multiple distinct rigid objects per env — state shape `(num_envs, num_objects, 13)`
- After `write_root_pose_to_sim` + `write_root_velocity_to_sim`, always call `reset()` to flush buffers
- State must be in world frame — add `env_origins` for per-env offsets
- Prefer static collider (no `rigid_props`) for decorative geometry; use kinematic rigid body only when tensor API access is needed
- Include `collision_props` on any prim that must collide
- Use `f"{__name__}:ClassName"` in `gym.register()` — never hardcode module paths
- Aggregate all tasks in `tasks/__init__.py` via sub-package imports
- Assert `env.unwrapped` type in custom wrappers; preserve `(num_envs, ...)` batch dim

## Reference Docs

See `doc/references/INDEX.md` for Isaac Lab API patterns (scene, spawning, state, registration, wrappers, colliders).

## Don'ts

- No rendering/prompt logic in env classes
- No Manager-based workflow or ManagerTermCfg
- No dynamic prim creation after `sim.reset()`
- No `omni.*` imports before AppLauncher init in entry scripts

## File Layout

```
exts/spatial_gym.core/spatial_gym/core/
  base_env.py, base_env_cfg.py, wrapper.py, wrapper_cfg.py,
  orchestrator.py, orchestrator_cfg.py, metrics.py, utils.py,
  agents/{protocol.py, random_agent.py, api_agent.py}

exts/spatial_gym.figural/spatial_gym/figural/
  {task}/__init__.py, cfg.py, env.py

exts/spatial_gym.environmental/spatial_gym/environmental/
  {task}/__init__.py, cfg.py, env.py
```
