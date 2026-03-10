# RigidObject: write_root_pose_to_sim — API Patterns
Source: https://isaac-sim.github.io/IsaacLab/main/source/tutorials/01_assets/run_rigid_object.html
## Imports
```python
import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
```
---
## Write State
### Set object pose directly in sim (teleport / reset)
```python
root_state = cone_object.data.default_root_state.clone()  # (num_envs, 13)
root_state[:, :3] += origins
cone_object.write_root_pose_to_sim(root_state[:, :7])      # pos(3) + quat(4), world frame
cone_object.write_root_velocity_to_sim(root_state[:, 7:])  # lin_vel(3) + ang_vel(3)
cone_object.reset()
```
> State must be in **world frame**, not the parent Xform frame.
---
## Simulation Step Hooks
```python
cone_object.write_data_to_sim()  # before sim.step()
sim.step()
cone_object.update(sim_dt)       # after sim.step(), refreshes .data
```