"""NovelPathDiscovery task — SceneCfg, EnvCfg, and VLMEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg
from spatial_gym.environmental.constants import ACTION_HELP_TEMPLATE

from .constants import ACTION_SPACE, ACTIONS, K_MAX, K_MAX_KEYFRAMES, TURN_PENALTY_ALPHA


@configclass
class NovelPathDiscoverySceneCfg(BaseSpatialSceneCfg):
    """Novel Path Discovery scene — loads an indoor scene USD as static geometry.

    Lighting is set dynamically in ``NovelPathDiscoveryEnv.__init__`` based on
    the dataset type (``interioragent`` / ``internscenes-gen`` / ``scenesmith``)
    via :func:`spatial_gym.environmental.utils.scene.configure_lighting`.
    """

    ground = None
    dome_light = None
    distant_light = None
    point_light = None

    scene_asset: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/scene",
        spawn=sim_utils.UsdFileCfg(usd_path="__placeholder__"),
    )

    # width/height are required by TiledCameraCfg; ``BaseSpatialEnv.__init__``
    # overwrites them from ``cfg.camera_width`` / ``cfg.camera_height``.
    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=20.955),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )


@configclass
class NovelPathDiscoveryEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Novel Path Discovery environment.

    Multi-turn navigation: the agent first observes ``K`` demo keyframes of a
    suboptimal Start→Goal tour, then has to reach the Goal cell along a path
    *shorter than the demo*. Episodes auto-terminate on Goal entry (no ``done``
    action). Per-pair step budget is ``⌈0.85 × L_demo⌉``; the orchestrator caps
    turns at 25.

    Actions tensor shape ``(N, ACTION_SPACE)`` — ``K_MAX``
    ``(action_idx, multiplier)`` pairs flat per row:
        ``[act_0, mult_0, ..., act_K-1, mult_K-1]``.
    """

    action_space = ACTION_SPACE
    observation_space = 1
    state_space = 0

    scene: NovelPathDiscoverySceneCfg = NovelPathDiscoverySceneCfg(
        num_envs=1,
        env_spacing=50.0,
        replicate_physics=False,
    )

    # RTX path tracing needs more frames than the default to converge.
    num_render_warmup: int = 8

    # Navigation parameters (shared with CR — same yaw / forward grid;
    # see ``environmental.constants.FORWARD_STEP_CELLS`` for the cell-step bridge).
    move_step: float = 0.5
    nav_height: float = 1.6

    # F1 difficulty tier — ``d_score = L_demo × (2 − fov_iou)`` thresholds 13/15.5.
    difficulty: int = 1   # 1=easy, 2=medium, 3=hard

    # Lighting: backdrop visibility (True = white/textured bg, False = black bg).
    visible_in_primary_ray: bool = True

    # DirectRLEnv ``episode_length_buf`` cap = orchestrator turn cap. The
    # per-env step-count truncation lives separately on ``self._max_step[i] =
    # ⌈0.85·L_demo⌉`` written in ``_reset_idx``. Sized to the orchestrator
    # cap so DirectRLEnv truncation never fires before the orchestrator
    # finishes its turns; ``env.__init__`` refreshes ``episode_length_s`` to
    # match.
    max_episode_steps: int = 25

    viewer: ViewerCfg = ViewerCfg(
        eye=(0.0, 0.0, 30.0),
        lookat=(0.0, 0.0, 0.0),
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        """Novel Path Discovery task-specific settings for logging.

        ``expected_orchestrator_max_turns`` is the fixed turn cap (25, not
        scaled with ``L_opt``). Emitted here so post-run analytics can diff
        against the actual ``OrchestratorCfg.max_turns``; ``evaluate.py``
        defaults to 10, so any NPD run that forgets ``--max_turns 25`` will
        silently truncate turns.
        """
        return {
            "move_step": self.move_step,
            "nav_height": self.nav_height,
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
            "k_max_actions_per_turn": K_MAX,
            "k_max_keyframes": K_MAX_KEYFRAMES,
            "turn_penalty_alpha": TURN_PENALTY_ALPHA,
            "expected_orchestrator_max_turns": 25,
        }

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.render = sim_utils.RenderCfg(rendering_mode="quality")


@dataclass
class NovelPathDiscoveryVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Novel Path Discovery task."""

    action_set: list[str] = field(default_factory=lambda: list(ACTIONS))
    system_prompt_template: str = (
        "You are a navigation agent in an indoor scene.\n\n"
        "Objective: Reach the Goal cell from the Start by a path SHORTER than "
        "the demo you'll see. Episode auto-terminates with SUCCESS when you "
        "enter the Goal cell — there is no `done` action.\n\n"
        "Image input:\n"
        "  Turn 0 — DEMO: keyframe images of a SUBOPTIMAL tour from Start to "
        "Goal, each captioned with the action that produced it.\n"
        "  Turn 1+ — CURRENT: your first-person view after each action sequence "
        "you submit.\n\n"
        "Actions (chain multiple per turn, comma-separated; {step}m grid, 90° rotations):\n"
        f"{ACTION_HELP_TEMPLATE}\n\n"
        "Note: If `move_forward N` is blocked at any sub-step, the whole action "
        "reverts and any actions after it are dropped. If the reply fails to "
        "parse, the entire sequence is discarded (no steps charged).\n\n"
        "Strategy:\n"
        "  1. The demo is a SURVEY of the layout, not a route to copy — a "
        "shorter path between Start and Goal already exists; find it.\n"
        "  2. Each turn, reply with one action or chain several — fewer turns "
        "= higher score, so plan ahead.\n\n"
        "Examples: move_forward 3 | move_forward 3, turn_left, move_forward 2 "
        "| turn_back, move_forward 4\n"
        "Reply with one or more comma-separated actions.\n\n"
        "Output format: wrap your final answer in <answer>...</answer>. "
        "The content inside is either a single action or a comma-separated "
        "chain (e.g. <answer>move_forward 3, turn_left, move_forward 2</answer>)."
    )
