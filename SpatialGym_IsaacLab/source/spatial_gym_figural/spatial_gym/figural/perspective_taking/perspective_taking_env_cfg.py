"""Perspective Taking (T3) -- SceneCfg, EnvCfg, and VLMEnvCfg.

Agent orbits a camera around a CLEVR scene (loaded from manifest) and finds
the viewpoint that matches a pre-rendered target image.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.core.scenes import TiledFloorSceneCfg

from .constants import ACTIONS, CAMERA_DISTANCE, SCENE_CENTER

# Fallback object material (used when no manifest is provided)
_FALLBACK_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.6, 0.6, 0.6), roughness=0.65, metallic=0.0,
)


@configclass
class PerspectiveTakingSceneCfg(TiledFloorSceneCfg):
    """Tiled-floor scene with CLEVR objects and orbital camera."""

    def _build_tiles(self, **_) -> None:  # type: ignore[override]
        # 12×12 tiles of 0.8 m each — matches CAMERA_DISTANCE=3.5 orbit scale
        super()._build_tiles(n=12, size=0.8)

    # CLEVR objects — fallback is a single cube; manifest overrides with MultiUsdFileCfg
    target_scene: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_scene",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(size=(0.3, 0.3, 0.3), visual_material=_FALLBACK_MATERIAL),
            ],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            random_choice=False,
        ),
        # z=0.16 — tile top is at 0.01 m, cube half-height is 0.15 m
        init_state=RigidObjectCfg.InitialStateCfg(pos=(SCENE_CENTER[0], SCENE_CENTER[1], 0.16)),
    )


@configclass
class PerspectiveTakingEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Perspective Taking (T3) environment.

    Agent-visible elevation range is ``[0°, 90°]`` on a discrete ``step_deg``
    grid (both endpoints included). Under the hood, ``el = 0°`` is rendered
    at ``MIN_EL_OFFSET_DEG`` (a tiny positive tilt) so the camera does not
    clip the floor; this offset is invisible to the agent.
    """

    action_space = 2  # (direction_index, multiplier)
    observation_space = 1
    state_space = 0

    scene: PerspectiveTakingSceneCfg = PerspectiveTakingSceneCfg(
        num_envs=1, env_spacing=500.0, replicate_physics=False,
    )

    max_episode_steps: int = 20
    difficulty: int = 1   # 1=easy, 2=medium, 3=hard

    # Orbit grid. ``step_deg`` must divide 360° and 90°.
    step_deg: float = 30.0

    viewer: ViewerCfg = ViewerCfg(
        eye=(CAMERA_DISTANCE, 0.0, CAMERA_DISTANCE * 0.6),
        lookat=SCENE_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        return {
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
            "step_deg": self.step_deg,
        }


@dataclass
class PerspectiveTakingVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Perspective Taking (T3)."""

    action_set: list[str] = field(default_factory=lambda: list(ACTIONS))
    system_prompt_template: str = (
        "Orbit a camera around a 3D scene to match the TARGET IMAGE.\n\n"
        "Angles (discrete grid, all values are multiples of {step_deg}°):\n"
        "  az (longitude) — 0° looks along +X; increases counter-clockwise seen from above. Wraps at 360°.\n"
        "  el (latitude)  — range [0°, 90°]; 0° = horizon, 90° = directly overhead.\n\n"
        "Actions (each unit = {step_deg}°; N is a signed integer, default +1):\n"
        "  az N — orbit: N>0 west→east (CCW from above), N<0 east→west. Wraps.\n"
        "  el N — tilt: N>0 up, N<0 down. FAILS (no-op) if el would leave [0°, 90°].\n"
        "  done — submit when your view matches the target.\n\n"
        "Examples: az 2 (rotate 2·{step_deg}° west→east), el -1, el 3, done.\n"
        "Reply with exactly one action."
    )
