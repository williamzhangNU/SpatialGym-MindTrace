# CLAUDE.md

## Project

SpatialGym — Isaac Lab extension for VLM spatial reasoning benchmark + GRPO training. Direct workflow only.

Three extensions (deps never cross): `spatial_gym_core` (base env, VLM env, orchestrator, agents, metrics, dynamics) ← `spatial_gym_figural` (tabletop) / `spatial_gym_environmental` (navigation). Each task = 3 files: `__init__.py` (gym register), `{task}_env_cfg.py` (Scene + Env + VLMEnv configs), `{task}_env.py` (Env + VLMEnv).

## Code Quality — top priority

- **Simple, short, clear** — minimal implementation; no redundancy, premature abstraction, or oversized files
- **Modular** — split by responsibility; reusable code lives in `spatial_gym_core/`
- **Dataclasses for all structured types** — `@configclass` for env configs; `@dataclass` elsewhere (wrappers, agents, orchestrator, I/O)
- **Type-annotate every signature** — avoid `Any` unless truly unavoidable
- **Strict layering** — envs handle tensors only (no VLM/rendering/prompt logic); `EnvCfg`/`VLMEnvCfg`/`AgentCfg`/`OrchestratorCfg` stay independent (never nested)
- **`DirectRLEnv` only** via `BaseSpatialEnv` — never Manager-based workflow or `ManagerTermCfg`

### Comments
- **Concise, intuitive, no fluff** — every comment/docstring earns its place; trim verbose phrasing
- Terse one-liners for trivial/private; complex or important functions need docstrings documenting inputs + outputs (`In:`/`Out:` style, or full Google `Args:`/`Returns:`/`Raises:` for base classes & public APIs)
- **Why, not what** — only non-obvious constraints, invariants, workarounds; justify magic numbers; declare side effects/preconditions
- No commented-out code; no restating-the-code comments

## Naming

- Classes: `{Task}SceneCfg(BaseSpatialSceneCfg)`, `{Task}Env(BaseSpatialEnv)`, `{Task}EnvCfg(BaseSpatialEnvCfg)`, `{Task}VLMEnv(BaseVLMEnv)`, `{Task}VLMEnvCfg(VLMEnvCfg)`
- Gym ID: `"SpatialGym-{TaskName}-v0"`; register with `f"{__name__}:ClassName"` (never hardcode module paths)

## Key Patterns

- **K×B parallelism**: `num_envs = K (variations) × B (repeats)`; `_variation_ids = env_id // B`; set in `BaseSpatialEnvCfg.__post_init__`. All assets declared before `sim.reset()` — never after.
- **VLM env factory**: each env exposes `create_vlm_env() → BaseVLMEnv`
- **Agent protocol**: stateless `VLMAgent.act(conversations: list[Conversation]) → list[str]`; history kept by orchestrator
- **Conversation**: `list[Message]`; `Message = {role, content: list[MessageContent]}`; `MessageContent = {type: "text"|"image", text?, image?}`
- **Entry scripts**: `argparse + AppLauncher`; AppLauncher inits before any `omni.*` import
- **Hydra config**: `@hydra_task_config(task, agent_entry_point)` from `isaaclab_tasks.utils.hydra` — resolves EnvCfg+AgentCfg, accepts `env.xxx=`/`agent.xxx=` overrides. Never add Hydra as a dependency.

## Isaac Lab Gotchas

- Prim paths: `/World/...` shared, `{ENV_REGEX_NS}/...` per-env cloned
- Late spawning in `_setup_scene()`: `clone_environments()` then `filter_collisions()`
- `replicate_physics=False` with `MultiAssetSpawnerCfg` / `MultiUsdFileCfg`
- After `write_root_pose_to_sim` + `write_root_velocity_to_sim`, always `reset()` to flush
- State in world frame — add `env_origins` for per-env offsets
- Static collider (no `rigid_props`) for decorative geometry; kinematic rigid body only when tensor API needed
- `InteractiveScene`: declare as `InteractiveSceneCfg` fields, access via `scene["name"]`

## References & Maintenance

- Isaac Lab API: see `doc/references/INDEX.md` (open only the file you need)
- Update `README.md` when setup/usage/CLI/features change
- Run relevant tests/linters after code changes

## File Layout

```
SpatialGym_IsaacLab/source/
  spatial_gym_core/spatial_gym/core/        base_env, vlm_env, assets, orchestrator,
                                            metrics, trajectory_logging,
                                            scenes/, utils/, agents/, dynamics/
  spatial_gym_{figural,environmental}/      {task}/{__init__, *_env_cfg, *_env}.py
```
