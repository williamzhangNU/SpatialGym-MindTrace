"""CLEVRSpatial task — Env and VLM Env for spatial relationship reasoning."""

from __future__ import annotations

import random
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import numpy as np
import torch

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .clevr_spatial_env_cfg import CLEVRSpatialEnvCfg, CLEVRSpatialVLMEnvCfg
from .constants import (
    CAMERA_EYE,
    COLORS_RGB,
    DIRECTION_VECS,
    MATERIAL_PROPS,
    OBJECT_CENTER,
    RELATION_NAMES,
)
from .scene_builder import CLEVRObject, CLEVRScene, build_scene


class CLEVRSpatialEnv(BaseSpatialEnv):
    """Single-turn CLEVR spatial reasoning environment.

    At each reset: procedurally generate objects, spawn them as static colliders,
    render one image, ask a spatial relationship question, check yes/no answer.
    """

    cfg: CLEVRSpatialEnvCfg

    def __init__(self, cfg: CLEVRSpatialEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        super().__init__(cfg, render_mode, **kwargs)

        # Point cameras at scene center
        eye = self.scene.env_origins + torch.tensor(CAMERA_EYE, device=self.device)
        target = self.scene.env_origins + torch.tensor(OBJECT_CENTER, device=self.device)
        self.scene["camera"].set_world_poses_from_view(eye, target)

        # Per-env state
        n = self.num_envs
        self._scenes: list[CLEVRScene | None] = [None] * n
        self._questions: list[str] = [""] * n
        self._answers: list[bool] = [False] * n
        self._agent_answers: list[bool | None] = [None] * n

        # Per-env RNGs
        self._rngs = [
            random.Random(derive_seed(cfg.seed, "clevr", self._variation_ids[i].item()))
            for i in range(n)
        ]

        # Track spawned prim paths for cleanup
        self._spawned_paths: list[list[str]] = [[] for _ in range(n)]

    # -- Scene setup --

    def _setup_scene(self) -> None:
        super()._setup_scene()

    # -- Step hooks --

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        # Parse answer: action index 1=yes, 2=no
        for i in range(self.num_envs):
            idx = int(actions[i, 0].item())
            if idx == 1:
                self._agent_answers[i] = True
            elif idx == 2:
                self._agent_answers[i] = False

    def _get_observations(self) -> dict:
        return super()._get_observations()

    def _get_rewards(self) -> torch.Tensor:
        rewards = torch.zeros(self.num_envs, device=self.device)
        for i in range(self.num_envs):
            if self._agent_answers[i] is not None:
                rewards[i] = 1.0 if self._agent_answers[i] == self._answers[i] else -1.0
        return rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        answered = torch.tensor(
            [a is not None for a in self._agent_answers],
            device=self.device, dtype=torch.bool,
        )
        truncated = self.episode_length_buf >= self.max_episode_length

        # Success = correct answer
        self._step_info["success"] = torch.tensor(
            [
                (self._agent_answers[i] == self._answers[i]) if self._agent_answers[i] is not None else False
                for i in range(self.num_envs)
            ],
            device=self.device, dtype=torch.bool,
        )
        return answered, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        for idx in env_ids:
            # Clean up previously spawned objects
            self._despawn_objects(idx)

            # Generate new scene
            seed = self._rngs[idx].randint(0, 2**31)
            scene = build_scene(seed=seed, num_objects=self.cfg.num_objects)
            self._scenes[idx] = scene

            # Spawn objects as static visual colliders
            self._spawn_objects(idx, scene)

            # Generate question and ground-truth answer
            q, a = self._generate_question(idx, scene)
            self._questions[idx] = q
            self._answers[idx] = a
            self._agent_answers[idx] = None

        # Render warmup for new objects
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

    # -- Object spawning via Isaac Lab sim_utils --

    def _spawn_objects(self, env_idx: int, scene: CLEVRScene) -> None:
        """Spawn CLEVR objects as static visual prims in the env."""
        import omni.usd
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = omni.usd.get_context().get_stage()
        env_origin = self.scene.env_origins[env_idx].cpu().numpy()
        paths: list[str] = []

        for obj in scene.objects:
            prim_path = f"/World/envs/env_{env_idx}/clevr_obj_{obj.index}"

            # World position = env_origin + object local position
            world_pos = (
                env_origin[0] + obj.position_3d[0],
                env_origin[1] + obj.position_3d[1],
                env_origin[2] + obj.position_3d[2],
            )

            r = obj.radius
            color = COLORS_RGB[obj.color]
            roughness, metallic = MATERIAL_PROPS[obj.material]

            # Create material
            mat_path = f"{prim_path}/Material"
            material = UsdShade.Material.Define(stage, mat_path)
            shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*color)
            )
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

            # Create shape
            if obj.shape == "cube":
                geom = UsdGeom.Cube.Define(stage, prim_path)
                geom.AddTranslateOp().Set(Gf.Vec3d(*world_pos))
                geom.AddScaleOp().Set(Gf.Vec3f(r, r, r))
            elif obj.shape == "sphere":
                geom = UsdGeom.Sphere.Define(stage, prim_path)
                geom.GetRadiusAttr().Set(r)
                geom.AddTranslateOp().Set(Gf.Vec3d(*world_pos))
            elif obj.shape == "cylinder":
                geom = UsdGeom.Cylinder.Define(stage, prim_path)
                geom.GetRadiusAttr().Set(r)
                geom.GetHeightAttr().Set(2.0 * r)
                geom.AddTranslateOp().Set(Gf.Vec3d(*world_pos))
            else:
                geom = UsdGeom.Cube.Define(stage, prim_path)
                geom.AddTranslateOp().Set(Gf.Vec3d(*world_pos))
                geom.AddScaleOp().Set(Gf.Vec3f(r, r, r))

            UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(material)
            paths.append(prim_path)

        self._spawned_paths[env_idx] = paths

    def _despawn_objects(self, env_idx: int) -> None:
        """Remove previously spawned CLEVR objects."""
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        for path in self._spawned_paths[env_idx]:
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                stage.RemovePrim(path)
        self._spawned_paths[env_idx] = []

    # -- Question generation --

    def _generate_question(self, env_idx: int, scene: CLEVRScene) -> tuple[str, bool]:
        """Generate a spatial relationship question with ground-truth answer.

        Returns (question_text, correct_answer_bool).
        """
        rng = self._rngs[env_idx]
        objs = scene.objects

        # Pick two distinct objects
        i = rng.randrange(len(objs))
        j = rng.randrange(len(objs))
        while j == i:
            j = rng.randrange(len(objs))

        # Pick a random relation
        relation = rng.choice(RELATION_NAMES)

        # Check ground truth
        answer = j in scene.relationships[relation][i]

        question = (
            f"Is the {objs[j].description} to the {relation} of "
            f"the {objs[i].description}?"
        )
        return question, answer

    # -- Info --

    def episode_info(self) -> dict:
        return {
            "questions": list(self._questions),
            "ground_truth": list(self._answers),
            "num_objects": [s.num_objects if s else 0 for s in self._scenes],
        }

    def create_vlm_env(self) -> CLEVRSpatialVLMEnv:
        return CLEVRSpatialVLMEnv(self, CLEVRSpatialVLMEnvCfg())


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------


class CLEVRSpatialVLMEnv(BaseVLMEnv):
    """VLM env for CLEVR spatial reasoning — single-turn yes/no questions."""

    cfg: CLEVRSpatialVLMEnvCfg

    def parse_action(self, text: str) -> dict:
        """Parse yes/no from VLM response."""
        t = text.strip().lower()
        if "yes" in t:
            return {"action": "yes"}
        if "no" in t:
            return {"action": "no"}
        return {"action": "noop"}

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Image + spatial relationship question."""
        env: CLEVRSpatialEnv = self.env  # type: ignore[assignment]
        question = env._questions[env_idx]
        return f"{IMAGE_PLACEHOLDER}\n\n{question}"

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template

    def sample_random_action(self, env_idx: int) -> str:
        return random.choice(["yes", "no"])
