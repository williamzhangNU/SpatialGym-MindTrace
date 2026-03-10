# Multi-Asset Spawning — API Patterns
Source: https://isaac-sim.github.io/IsaacLab/main/source/how-to/multi_asset_spawning.html
## Imports
```python
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
```
## Configuration
**MultiAssetSpawnerCfg** — randomly pick one primitive shape per env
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
**MultiUsdFileCfg** — randomly pick one USD per env; all USDs must share identical link/joint structure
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
**RigidObjectCollectionCfg** — multiple rigid objects per env via single physics view
```python
object_collection: RigidObjectCollectionCfg = RigidObjectCollectionCfg(
    rigid_objects={
        "object_A": RigidObjectCfg(prim_path="/World/envs/env_.*/Object_A", spawn=sim_utils.SphereCfg(...)),
        "object_B": RigidObjectCfg(prim_path="/World/envs/env_.*/Object_B", spawn=sim_utils.CuboidCfg(...)),
    }
)
```
## Write State
**Reset collection** — `object_state`: `(num_envs, num_objects, 13)`
```python
object_state = collection.data.default_object_state.clone()
object_state[..., :3] += scene.env_origins.unsqueeze(1)
collection.write_object_link_pose_to_sim(object_state[..., :7])
collection.write_object_com_velocity_to_sim(object_state[..., 7:])
```
## Scene Setup
```python
# Required when envs differ — disables physics replication assumption
scene_cfg = MySceneCfg(num_envs=2048, env_spacing=2.0, replicate_physics=False)
```