# Interactive Scene — API Patterns

Source: https://isaac-sim.github.io/IsaacLab/main/source/tutorials/02_scene/create_scene.html

---

## Relevant Imports

```python
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
```

---

## Configuration

**Define a scene config class**

```python
# Inherit from InteractiveSceneCfg; field names become scene access keys
@configclass
class CubeSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg()
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    # {ENV_REGEX_NS} → cloned per env, resolved to /World/envs/env_{i}/Cube
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.1, 0.1, 0.1),
            ...
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
    )
```

> **Prim path rule:** Use an absolute path (e.g. `/World/...`) for shared, non-cloned prims (ground, lights). Use `{ENV_REGEX_NS}/...` for per-environment prims.

---

## Creation

**In Direct RL Env**

```python
# it's already implemented in __init__ of DirectRLEnv:
with Timer("[INFO]: Time taken for scene creation", "scene_creation"):
    self.scene = InteractiveScene(self.cfg.scene)
    self._setup_scene()         # add any extra prims / wiring after base creation
```

**Standalone / tutorial pattern**

```python
# num_envs controls clone count; env_spacing sets grid spacing in metres
scene_cfg = CubeSceneCfg(num_envs=32, env_spacing=2.0)
scene = InteractiveScene(scene_cfg)
```

**Access a scene entity by key**

```python
# Key matches the field name defined in the config class
cube = scene["cube"]
```

---

## clone_environments

**When and why to call it manually**

Auto-cloning runs once at init, so prims added later under {ENV_REGEX_NS} stay only in env_0 unless you call scene.clone_environments() after spawning them, before simulation starts.

---

## Guidelines

- **Prefer `InteractiveScene` for all scene setup.** 
- **Better to Declare every reusable asset in the config class.** 
- **Use `{ENV_REGEX_NS}` consistently for per-environment prims.**
- **Call `clone_environments()` again after any late prim spawning in `_setup_scene`.** 
- **Call `filter_collisions()` after the final `clone_environments()` call**