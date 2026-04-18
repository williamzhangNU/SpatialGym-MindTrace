"""SpatialRelation task — SceneCfg, EnvCfg, and VLMEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.core.scenes import GridSceneCfg

from .constants import CAMERA_EYE, CAMERA_TARGET


def _target_slot(idx: int) -> RigidObjectCfg:
    """RigidObjectCfg for a target child prim (spawned by the parent container)."""
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/target_objects/target_{idx}",
        spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )


@configclass
class SpatialRelationSceneCfg(GridSceneCfg):
    """Spatial Relation scene — grid booth with target and background objects.

    Inherits grid lines, staging area, and north marker from ``GridSceneCfg``.

    * ``target_objects`` container spawns a single USD whose children
      (``target_0`` … ``target_{N_MAX-1}``) each represent one movable target.
      Each child is registered as an independent ``RigidObjectCfg(spawn=None)``
      so ``write_root_pose_to_sim`` can control them individually.
    * ``background_objects`` is a static container USD; individual positions
      are read from manifest meta at reset time (no RigidObjectCfg needed).
    """

    # Container: spawns the targets USD; children become sub-prims
    target_objects: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/target_objects",
        spawn=sim_utils.CuboidCfg(size=(0.06, 0.06, 0.06)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    # Individual target slots (spawn=None — prims created by parent USD)
    target_0: RigidObjectCfg = _target_slot(0)
    target_1: RigidObjectCfg = _target_slot(1)
    target_2: RigidObjectCfg = _target_slot(2)
    target_3: RigidObjectCfg = _target_slot(3)

    # Background objects — single static container, positions in manifest meta
    background_objects: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/background_objects",
        spawn=sim_utils.CuboidCfg(size=(0.06, 0.06, 0.06)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )


@configclass
class SpatialRelationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Spatial Relation environment."""

    action_space = 3  # (action_type, target_idx, cell_encoded)
    observation_space = 1
    state_space = 0

    scene: SpatialRelationSceneCfg = SpatialRelationSceneCfg(
        num_envs=1, env_spacing=12.0, replicate_physics=False,
    )

    difficulty: int = 1
    grid_size: int = 7
    max_episode_steps: int = 10
    num_render_warmup: int = 8

    viewer: ViewerCfg = ViewerCfg(
        eye=CAMERA_EYE,
        lookat=CAMERA_TARGET,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        return {
            "difficulty": self.difficulty,
            "grid_size": self.grid_size,
            "max_episode_steps": self.max_episode_steps,
        }


@dataclass
class SpatialRelationVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Spatial Relation task."""

    action_set: list[str] = field(
        default_factory=lambda: ["noop", "place", "done"],
    )
    system_prompt_template: str = (
        "Place target objects on a grid to satisfy spatial constraints.\n\n"
        "You see a top-down view of a {grid_size}x{grid_size} grid "
        "(columns A-{max_col}, rows 1-{grid_size}). North is up.\n"
        "Background objects (fixed) serve as spatial reference points.\n"
        "Target objects start in the staging area south of the grid.\n\n"
        "Actions:\n"
        "  place(<description>, <cell>) - place a target on a grid cell.\n"
        "    Example: place(red cube, D5)\n"
        "  done - submit when all constraints are satisfied.\n\n"
        "Reply with exactly one action per turn."
    )
