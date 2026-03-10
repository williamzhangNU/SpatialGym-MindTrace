# Reference Index

Quick lookup for Isaac Lab API patterns. Read the linked file only when you need that specific pattern.

---

## [isaaclab_project_structure.md](isaaclab_project_structure.md)
**Extension layout, gym registration, entry-point conventions.**
Covers the canonical directory layout for Isaac Lab extensions (`scripts/`, `source/<ext>/tasks/direct/<task>/`). Shows how to call `gym.register()` correctly using `f"{__name__}:ClassName"` (never hardcode module paths), how to aggregate all task registrations via a top-level `tasks/direct/__init__.py`, and pitfalls like duplicate extension names causing silent import shadowing.

---

## [interactive_scene.md](interactive_scene.md)
**`InteractiveSceneCfg` / `InteractiveScene` setup, prim path rules, late-spawning.**
Explains how to define a scene config class with `@configclass`, the distinction between absolute paths (shared prims: ground, lights) and `{ENV_REGEX_NS}/...` (per-env cloned prims), and how `InteractiveScene` is created inside `DirectRLEnv.__init__`. Also covers when to call `clone_environments()` manually (after late prim spawning in `_setup_scene`) and why `filter_collisions()` must follow the final clone call.

---

## [spawn_multiple_assets.md](spawn_multiple_assets.md)
**Heterogeneous assets across envs: `MultiAssetSpawnerCfg`, `MultiUsdFileCfg`, `RigidObjectCollectionCfg`.**
`MultiAssetSpawnerCfg` randomly picks a primitive shape per env at reset; `MultiUsdFileCfg` picks from a list of USD files (all must share identical link/joint structure). `RigidObjectCollectionCfg` manages multiple distinct rigid objects per env via a single physics view with state tensor shape `(num_envs, num_objects, 13)`. **Critical:** both multi-asset spawners require `replicate_physics=False` on the scene config.

---

## [rigidobject_change_state.md](rigidobject_change_state.md)
**Resetting / teleporting `RigidObject` state, step hook order.**
Shows the exact API to reset a rigid object: clone `default_root_state`, add `env_origins` (world frame required), call `write_root_pose_to_sim` + `write_root_velocity_to_sim`, then `reset()` to flush buffers. Also documents the mandatory step hook order for standalone scripts: `write_data_to_sim()` → `sim.step()` → `update(sim_dt)`. In `DirectRLEnv` this is handled automatically.

---

## [background_scene_static_collider.md](background_scene_static_collider.md)
**Static collider vs kinematic rigid body — when to use each.**
Two ways to make a prim immovable: (1) *Static collider* — no `rigid_props`, pure collision geometry, zero physics overhead, not accessible via `RigidObject` API; (2) *Kinematic rigid body* — has `rigid_props` with `kinematic_enabled=True`, forces don't move it but it remains accessible through `RigidObject` and the physics tensor API. Always include `collision_props` if the prim must participate in collision detection.

---

## [gym_wrapper.md](gym_wrapper.md)
**Custom `gym.Wrapper` patterns for `DirectRLEnv`, standard wrappers.**
Shows the minimal custom wrapper skeleton (assert `env.unwrapped` type, preserve `(num_envs, ...)` tensor batch dim). Also covers standard Isaac Lab wrappers: `OrderEnforcing` (reset-before-step), `RecordVideo` with `step_trigger`, and `Sb3VecEnvWrapper` (must be applied last). Note: SpatialGym uses its own `BaseVLMWrapper` instead of these RL-library wrappers — this doc is background reference.
