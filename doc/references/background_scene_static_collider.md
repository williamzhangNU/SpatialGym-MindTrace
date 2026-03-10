# Making a Physics Prim Fixed — API Patterns
Source: https://isaac-sim.github.io/IsaacLab/main/source/how-to/make_fixed_prim.html
## Relevant Imports
```python
import isaaclab.sim as sim_utils
```
---
## Static Collider
```python
# Spawn a cone with collision but NO rigid body — fully static, zero physics overhead
cone_spawn_cfg = sim_utils.ConeCfg(
    radius=0.15,
    height=0.5,
    collision_props=sim_utils.CollisionPropertiesCfg(),
    ..,
)
cone_spawn_cfg.func(..)
```
> **Note:** No `rigid_props` → not accessible via `assets.RigidObject` / physics tensor API.
---
## Kinematic Rigid Body
```python
# Spawn a cone with rigid body schema but fixed in place via kinematic_enabled=True
# Use this when you need RigidObject API access but want a static (immovable) body
cone_spawn_cfg = sim_utils.ConeCfg(
    radius=0.15,
    height=0.5,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    collision_props=sim_utils.CollisionPropertiesCfg(),
    ..,
)
cone_spawn_cfg.func(..)
```
> **Key difference vs. static collider:** `kinematic_enabled=True` keeps the rigid body schema intact, so the prim **is** accessible through `assets.RigidObject` and the physics tensor API, but physics forces do not move it.
---
## Quick Comparison
| Approach | `rigid_props` | `kinematic_enabled` | Physics tensor API | Collides |
|---|---|---|---|---|
| Static Collider | ✗ | N/A | ✗ | ✓ |
| Kinematic Rigid Body | ✓ | `True` | ✓ | ✓ |