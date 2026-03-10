# CLAUDE.md

## Project

SpatialGym — Isaac Lab extension for VLM spatial reasoning benchmark + GRPO training. Direct workflow only (not Manager-based).

## Architecture

Three extensions: `spatial_gym.core` (base env, wrapper, orchestrator, agents, metrics), `spatial_gym.figural` (tabletop tasks), `spatial_gym.environmental` (navigation tasks). Dependencies: figural → core, environmental → core, never cross.

Each task = 3 files: `__init__.py` (gym register), `cfg.py` (EnvCfg + WrapperCfg), `env.py` (Env + TaskWrapper).

## Code Standards

- **All config/data structures are dataclasses** — use `@configclass` for env configs (Isaac Lab pattern), plain `@dataclass` for wrapper/agent/orchestrator configs
- **Type annotations on every function signature** — no `Any` unless truly unavoidable
- **Docstrings**: Google style, one-liner for trivial methods, full for public API
- **No Manager-based workflow** — all envs inherit `DirectRLEnv` via `BaseSpatialEnv`
- **No VLM logic inside env** — env handles only tensors; text↔tensor mapping lives in wrapper
- **Config boundaries are strict**: EnvCfg, WrapperCfg, AgentCfg, OrchestratorCfg are independent dataclasses; never nest one inside another

## Naming

- Env class: `{Task}Env(BaseSpatialEnv)` — e.g. `MentalRotationEnv`
- Env config: `{Task}EnvCfg(BaseSpatialEnvCfg)`
- Wrapper: `{Task}Wrapper(BaseVLMWrapper)`
- Wrapper config: `{Task}WrapperCfg(WrapperCfg)`
- Gym ID: `"SpatialGym-{TaskName}-v0"`

## K×B Parallelism

`num_envs = num_variations (K) × num_repeats (B)`. Variation assignment: `_variation_ids = env_id // B`. Set in `BaseSpatialEnvCfg.__post_init__`. All assets declared before `sim.reset()`.

## Key Patterns

- **Wrapper factory**: each env exposes `create_wrapper() → BaseVLMWrapper` so entry scripts need zero task-specific imports
- **Agent protocol**: `VLMAgent.act(conversations: list[Conversation]) → list[str]` — stateless, conversation history maintained by orchestrator
- **Conversation**: `list[Message]`, where `Message = {role, content: list[MessageContent]}`, `MessageContent = {type: "text"|"image", text?, image?}`
- **Entry scripts**: `argparse + AppLauncher` (not Hydra decorator) — AppLauncher must init before any `omni.*` imports

## File Layout Reference

```
exts/spatial_gym.core/spatial_gym/core/
  __init__.py, base_env.py, base_env_cfg.py, wrapper.py, wrapper_cfg.py,
  orchestrator.py, orchestrator_cfg.py, metrics.py, utils.py,
  agents/{__init__.py, protocol.py, random_agent.py, api_agent.py}

exts/spatial_gym.figural/spatial_gym/figural/
  __init__.py
  {task}/__init__.py, cfg.py, env.py    # per task

exts/spatial_gym.environmental/spatial_gym/environmental/
  __init__.py
  {task}/__init__.py, cfg.py, env.py    # per task
```

## Isaac Lab Reference Docs

See `doc/references/INDEX.md` for summaries and links to all Isaac Lab API reference files (scene setup, asset spawning, rigid object state, gym registration, wrappers, static colliders). Read the index first, then open only the file you need.

## Don'ts

- Don't create separate CSS/JS files — not a web project
- Don't add Hydra as a dependency
- Don't put rendering/prompt logic in env classes
- Don't nest AgentCfg or WrapperCfg inside OrchestratorCfg
- Don't use Manager-based workflow or ManagerTermCfg
- Don't dynamically create prims after `sim.reset()`
- Don't import `omni.*` before AppLauncher initialization in entry scripts