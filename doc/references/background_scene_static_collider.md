# Making a Physics Prim Fixed — API Patterns

Source: https://isaac-sim.github.io/IsaacLab/main/source/how-to/make_fixed_prim.html

---

## Relevant Imports

```python
import isaaclab.sim as sim_utils
```

---

## Static Collider

Spawn a prim with collision but **no** rigid body schema — fully static, zero physics overhead.

```python
cone_spawn_cfg = sim_utils.ConeCfg(
    radius=0.15,
    height=0.5,
    collision_props=sim_utils.CollisionPropertiesCfg(),
)
cone_spawn_cfg.func("/World/Cone", cone_spawn_cfg)
```

> **Note:** No `rigid_props` → not accessible via `assets.RigidObject` / physics tensor API.

---

## Kinematic Rigid Body

Spawn with rigid body schema but fixed in place via `kinematic_enabled=True`.

```python
cone_spawn_cfg = sim_utils.ConeCfg(
    radius=0.15,
    height=0.5,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    collision_props=sim_utils.CollisionPropertiesCfg(),
)
cone_spawn_cfg.func("/World/Cone", cone_spawn_cfg)
```

> **Key difference vs. static collider:** `kinematic_enabled=True` keeps the rigid body schema intact — prim **is** accessible through `assets.RigidObject` and physics tensor API, but physics forces do not move it.

---

## Quick Comparison

| Approach | `rigid_props` | `kinematic_enabled` | Physics tensor API | Collides |
|---|---|---|---|---|
| Static Collider | ✗ | N/A | ✗ | ✓ |
| Kinematic Rigid Body | ✓ | `True` | ✓ | ✓ |
---

## Guidelines

- **Use Static Collider (Preferred)** for purely decorative/environmental geometry — no physics overhead, no API access needed.
- **Use Kinematic Rigid Body** when you need to read/write state via `RigidObject` or the physics tensor API but the object must not move under forces.
- **Never omit `collision_props`** if you want the prim to participate in collision detection regardless of approach.

