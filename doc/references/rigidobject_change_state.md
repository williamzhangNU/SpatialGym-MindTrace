# RigidObject: Change State — API Patterns

Source: https://isaac-sim.github.io/IsaacLab/main/source/tutorials/01_assets/run_rigid_object.html

---

## Relevant Imports

```python
import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
```

---

## Write State

Set object pose directly in sim (teleport / reset).

```python
root_state = cone_object.data.default_root_state.clone()  # (num_envs, 13)
root_state[:, :3] += origins
cone_object.write_root_pose_to_sim(root_state[:, :7])      # pos(3) + quat(4), world frame
cone_object.write_root_velocity_to_sim(root_state[:, 7:])  # lin_vel(3) + ang_vel(3)
cone_object.reset()
```

> **Note:** State must be in **world frame**, not the parent Xform frame.

---

## Simulation Step Hooks

```python
cone_object.write_data_to_sim()  # call before sim.step()
sim.step()
cone_object.update(sim_dt)       # call after sim.step() — refreshes .data
```

> **In `DirectRLEnv` this is handled automatically** — each decimation sub-step runs `_apply_action()` → `scene.write_data_to_sim()` → `sim.step()` → `scene.update(dt)`. Manual calls are only needed in standalone scripts.

---

## Guidelines

- **Always call `reset()` after writing pose/velocity** to flush internal buffers.
- **State must be in world frame** — add `env_origins` when working with per-env offsets.
- **Maintain the step hook order:** `write_data_to_sim()` → `sim.step()` → `update(sim_dt)`.

