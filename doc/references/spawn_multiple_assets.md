# Multi-Asset Spawning — API Patterns

Source: https://isaac-sim.github.io/IsaacLab/main/source/how-to/multi_asset_spawning.html

---

## Relevant Imports

```python
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
```

---

## MultiAssetSpawnerCfg

Randomly pick one primitive shape per env at reset.

```python
spawn=sim_utils.MultiAssetSpawnerCfg(
    assets_cfg=[
        sim_utils.ConeCfg(radius=0.3, height=0.6),
        sim_utils.CuboidCfg(size=(0.3, 0.3, 0.3)),
        sim_utils.SphereCfg(radius=0.3),
    ],
    random_choice=True,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
    collision_props=sim_utils.CollisionPropertiesCfg(),
)
```

---

## MultiUsdFileCfg

Randomly pick one USD per env; all USDs must share identical link/joint structure.

```python
spawn=sim_utils.MultiUsdFileCfg(
    usd_path=[
        f"{ISAACLAB_NUCLEUS_DIR}/Robots/ANYbotics/ANYmal-C/anymal_c.usd",
        f"{ISAACLAB_NUCLEUS_DIR}/Robots/ANYbotics/ANYmal-D/anymal_d.usd",
    ],
    random_choice=True,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    articulation_props=sim_utils.ArticulationRootPropertiesCfg(),
)
```

---

## RigidObjectCollectionCfg

Multiple rigid objects per env via a single physics view.

```python
object_collection: RigidObjectCollectionCfg = RigidObjectCollectionCfg(
    rigid_objects={
        "object_A": RigidObjectCfg(prim_path="/World/envs/env_.*/Object_A", spawn=sim_utils.SphereCfg(...)),
        "object_B": RigidObjectCfg(prim_path="/World/envs/env_.*/Object_B", spawn=sim_utils.CuboidCfg(...)),
    }
)
```

**Reset collection state** — `object_state` shape: `(num_envs, num_objects, 13)`

```python
object_state = collection.data.default_object_state.clone()
object_state[..., :3] += scene.env_origins.unsqueeze(1)
collection.write_object_link_pose_to_sim(object_state[..., :7])
collection.write_object_com_velocity_to_sim(object_state[..., 7:])
```

---

## Scene Setup

```python
# replicate_physics=False is REQUIRED when envs use different assets (MultiAssetSpawnerCfg / MultiUsdFileCfg)
scene_cfg = MySceneCfg(num_envs=2048, env_spacing=2.0, replicate_physics=False)
```

> **IMPORTANT:** `replicate_physics=False` is **mandatory** with `MultiAssetSpawnerCfg` and `MultiUsdFileCfg`. The default `replicate_physics=True` assumes all envs are identical — leaving it on with heterogeneous assets causes silent physics errors or crashes.

---

## Guidelines

- **Always set `replicate_physics=False`** when using `MultiAssetSpawnerCfg` or `MultiUsdFileCfg`.
- **`MultiUsdFileCfg` requires identical link/joint structure** across all USD files — only visuals/inertia may differ.
- **Use `RigidObjectCollectionCfg`** when you need multiple distinct rigid objects per env accessible through a single physics view.
- **State tensor shape for collections is `(num_envs, num_objects, 13)`** — unsqueeze `env_origins` when offsetting positions.
- **Set `random_choice=False` for reproducibility**
