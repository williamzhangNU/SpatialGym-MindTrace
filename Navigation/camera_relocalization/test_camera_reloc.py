"""Camera Relocalization env — test script.

Tests all 8 navigation actions plus submit across multiple random scenarios.
Outputs egocentric images (goal + initial + each action step) to:
  <scene_dir>/camera_reloc_test/

Usage:
    PYTHONPATH=/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_contrib:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl:/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_core:/home/user/jingwen/SpatialGym/Navigation \\
    /home/user/isaacsim/python.sh \\
    /home/user/jingwen/SpatialGym/Navigation/camera_relocalization/test_camera_reloc.py \\
    [--scene-usd /path/to/scene.usda] [--num-scenarios 5] [--difficulty 1] [--headless]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── AppLauncher MUST be created before any omni.* / isaaclab imports ──────────
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--scene-usd", type=Path,
    default=Path("/home/user/jingwen/Data/test_subset/interioragent/kujiale_0003/kujiale_0003.usda"),
    help="Path to scene USD/USDA file.",
)
parser.add_argument("--num-scenarios", type=int, default=5, help="Number of random scenarios to test.")
parser.add_argument("--difficulty", type=int, default=1, choices=[1, 2, 3], help="Difficulty level.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True   # required for TiledCamera rendering

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ── Now safe to import isaaclab and spatial_gym ────────────────────────────────

# Make sure SpatialGym_IsaacLab source is on path (for spatial_gym.core)
_CORE_SRC = Path(__file__).parent.parent.parent / "SpatialGym_IsaacLab" / "source" / "spatial_gym_core"
_NAV_SRC = Path(__file__).parent.parent
for _p in [_CORE_SRC, _NAV_SRC]:
    s = str(_p)
    if s not in sys.path:
        sys.path.insert(0, s)

import torch  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from camera_relocalization.camera_relocalization_env_cfg import (  # noqa: E402
    CameraRelocEnvCfg, CameraRelocVLMEnvCfg, _YAW_ANGLES,
)
from camera_relocalization.camera_relocalization_env import CameraRelocEnv  # noqa: E402
import math  # noqa: E402


def save_image(img: torch.Tensor | np.ndarray, path: Path) -> None:
    """Save a uint8 (H, W, 3) tensor or array as PNG."""
    if isinstance(img, torch.Tensor):
        arr = img.cpu().numpy()
    else:
        arr = np.asarray(img)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def main() -> None:
    scene_usd = args.scene_usd.resolve()
    if not scene_usd.exists():
        raise FileNotFoundError(f"Scene USD not found: {scene_usd}")

    # Output directory: next to the scene file
    out_dir = scene_usd.parent / "camera_reloc_test"
    out_dir.mkdir(exist_ok=True)
    print(f"[Test] Output dir: {out_dir}")

    print("=" * 70)
    print("Camera Relocalization Env — Test")
    print(f"  Scene     : {scene_usd}")
    print(f"  Scenarios : {args.num_scenarios}")
    print(f"  Difficulty: {args.difficulty}")
    print("=" * 70)

    cfg = CameraRelocEnvCfg()
    cfg.scene_usds = [str(scene_usd)]
    cfg.num_variations = 1
    cfg.num_repeats = 1
    cfg.difficulty = args.difficulty
    cfg.max_episode_steps = 30
    cfg.camera_width = 512
    cfg.camera_height = 512

    env = CameraRelocEnv(cfg)
    vlm_env = env.create_vlm_env()

    print(f"\n[Test] Walkable grid will be built on first reset...")

    # All non-submit actions to iterate through
    all_actions = [
        "move_forward", "move_backward",
        "strafe_left", "strafe_right",
        "turn_left", "turn_right", "turnaround",
    ]

    for scenario in range(args.num_scenarios):
        print(f"\n{'='*60}")
        print(f"Scenario {scenario}")
        print(f"{'='*60}")

        obs, info = vlm_env.reset()
        imgs = obs["image"][0]

        cx, cy = env.pos_local(0)
        gx, gy = env.goal_pos_local(0)
        c_yaw = env.yaw_deg(0)
        g_yaw = env.goal_yaw_deg(0)

        print(f"  Goal    : pos=({gx:.1f}, {gy:.1f})  yaw={g_yaw:.0f}°")
        print(f"  Initial : pos=({cx:.1f}, {cy:.1f})  yaw={c_yaw:.0f}°")

        assert len(imgs) == 2, f"Expected 2 images at reset, got {len(imgs)}"

        save_image(imgs[0], out_dir / f"s{scenario:02d}_goal.png")
        save_image(imgs[1], out_dir / f"s{scenario:02d}_init.png")
        print(f"  Saved: s{scenario:02d}_goal.png + s{scenario:02d}_init.png")

        # Test each action type once
        for step_i, action in enumerate(all_actions):
            obs, rewards, terminated, truncated, info = vlm_env.step([action])
            imgs = obs["image"][0]
            assert len(imgs) == 1, f"Expected 1 image at step, got {len(imgs)}"

            px, py = env.pos_local(0)
            p_yaw = env.yaw_deg(0)
            save_image(imgs[0], out_dir / f"s{scenario:02d}_step{step_i:02d}_{action}.png")
            print(f"  Step {step_i:02d} [{action:15s}]: pos=({px:.1f},{py:.1f}) yaw={p_yaw:.0f}°")

            if terminated[0] or truncated[0]:
                print("  Episode ended early — reset for next actions")
                obs, info = vlm_env.reset()
                imgs = obs["image"][0]
                assert len(imgs) == 2

        # Test submit action
        obs, rewards, terminated, truncated, info = vlm_env.step(["submit"])
        success = info.get("success", torch.tensor([False]))[0].item()
        print(f"  Submit: terminated={terminated[0].item()}  success={success}")
        print(f"  Final:  pos=({env.pos_local(0)[0]:.1f},{env.pos_local(0)[1]:.1f})  "
              f"goal=({env.goal_pos_local(0)[0]:.1f},{env.goal_pos_local(0)[1]:.1f})")

    env.close()
    print(f"\n✓ Test complete. {args.num_scenarios} scenarios tested.")
    print(f"  Images saved to: {out_dir}")
    print(f"  Each scenario has: goal.png + init.png + {len(all_actions)} action views")


if __name__ == "__main__":
    main()
    simulation_app.close()
