"""Vis score visualization — sample positions, render, sort by omnidirectional vis score.

Generates an HTML page with rendered camera images sorted by vis score
(high to low) so the user can visually determine a good threshold for
filtering "bad viewpoints" when pre-computing difficulty scores.

Usage::

    PYTHONPATH=/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_contrib:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl:/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_core:/home/user/jingwen/SpatialGym/Navigation \\
    /home/user/isaacsim/python.sh \\
    /home/user/jingwen/SpatialGym/Navigation/camera_relocalization/visualize_vis.py \\
    --scene-usd /path/to/scene.usda --num-samples 20 --headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--scene-usd", type=Path,
    default=Path("/home/user/jingwen/Data/test_subset/internscenes-gen/livingroom/7209/composed_scene.usd"),
)
parser.add_argument("--num-samples", type=int, default=20, help="Number of positions to sample.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# Safe to import after AppLauncher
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
    CameraRelocEnvCfg, CameraRelocVLMEnvCfg,
    _YAW_ANGLES,
)
from camera_relocalization.camera_relocalization_env import CameraRelocEnv  # noqa: E402
from scene_preprocessor.common.walkable_grid import (  # noqa: E402
    weighted_visible_cells, load_walkable_cells,
)


def save_image(img: torch.Tensor | np.ndarray, path: Path) -> None:
    if isinstance(img, torch.Tensor):
        arr = img.cpu().numpy()
    else:
        arr = np.asarray(img)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def detect_lighting(scene_usd: Path) -> str:
    usd_str = str(scene_usd).lower()
    if "internscenes" in usd_str:
        return "internscenes"
    elif "scenesmith" in usd_str:
        return "scenesmith"
    return "interioragent"


def main() -> None:
    scene_usd = args.scene_usd.resolve()
    scene_dir = scene_usd.parent
    out_dir = scene_dir / "vis_visualization"
    out_dir.mkdir(exist_ok=True)

    # Load walkable grid for FOV computation
    walkable_json = scene_dir / "walkable_cells.json"
    if not walkable_json.exists():
        print(f"ERROR: No walkable_cells.json in {scene_dir}")
        simulation_app.close()
        return

    (step, cells_list, walkable, room_ids, adjacency,
     components, height_map, room_cells) = load_walkable_cells(walkable_json)

    if components:
        main_comp = [cells_list[i] for i in components[0]]
    else:
        main_comp = cells_list

    # Parity grouping
    cells_per_move = max(1, round(0.5 / step))
    parity_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ix, iy in main_comp:
        key = (ix % cells_per_move, iy % cells_per_move)
        parity_groups.setdefault(key, []).append((ix, iy))
    positions = max(parity_groups.values(), key=len)

    # Compute omnidirectional vis score for each position (sum of 4 yaws)
    # and best yaw (for rendering orientation)
    print(f"Computing vis scores for {len(positions)} positions...")
    fov_kw = dict(
        room_cells=room_cells, height_map=height_map,
        camera_height=1.6, h_fov_deg=90.0, v_fov_deg=90.0,
        grid_step=step,
    )

    scored_positions: list[tuple[float, int, int, int]] = []  # (omni_vis, ix, iy, best_yaw)
    for ix, iy in positions:
        omni_vis = 0.0
        best_score = 0.0
        best_yaw = 0
        for yaw in range(4):
            vis = weighted_visible_cells(ix, iy, yaw, walkable, **fov_kw)
            s = sum(vis.values())
            omni_vis += s
            if s > best_score:
                best_score = s
                best_yaw = yaw
        scored_positions.append((omni_vis, ix, iy, best_yaw))

    # Sort by FOV score descending
    scored_positions.sort(reverse=True)

    # Sample evenly across the distribution
    n = min(args.num_samples, len(scored_positions))
    if n <= 0:
        print("No positions to sample")
        simulation_app.close()
        return

    # Take evenly spaced indices
    indices = [int(i * len(scored_positions) / n) for i in range(n)]
    samples = [scored_positions[i] for i in indices]

    print(f"Selected {len(samples)} samples, FOV range: "
          f"{samples[0][0]:.3f} → {samples[-1][0]:.3f}")

    # Create environment for rendering
    lighting = detect_lighting(scene_usd)
    env_cfg = CameraRelocEnvCfg()
    env_cfg.scene_usds = [str(scene_usd)]
    env_cfg.num_variations = 1
    env_cfg.num_repeats = 1
    env_cfg.camera_width = 512
    env_cfg.camera_height = 512
    env_cfg.max_episode_steps = 10
    env_cfg.difficulty = 1
    env_cfg.lighting = lighting

    env = CameraRelocEnv(env_cfg)
    env.reset()

    # Render each sample
    print(f"Rendering {len(samples)} viewpoints...")
    rendered: list[tuple[float, str]] = []

    for si, (score, ix, iy, yaw) in enumerate(samples):
        # Set camera position
        env._pos_idx[0, 0] = ix
        env._pos_idx[0, 1] = iy
        env._yaw_idx[0] = yaw
        env._write_camera_poses(torch.tensor([0], device=env.device))
        env.scene.write_data_to_sim()
        env.sim.step(render=True)
        env.scene.update(env.physics_dt)
        env._render_warmup()

        # Capture image
        rgb = env.scene["camera"].data.output["rgb"][0, ..., :3]
        fname = f"vis_{si:03d}_score{score:.3f}.png"
        save_image(rgb, out_dir / fname)
        rendered.append((score, fname))

        if (si + 1) % 10 == 0:
            print(f"  {si + 1}/{len(samples)} rendered...")

    env.close()

    # Generate HTML
    html_parts = [
        "<!DOCTYPE html><html><head>",
        "<title>Vis Score Visualization</title>",
        "<style>",
        "body{background:#1a1a2e;color:#e0e0e0;font-family:sans-serif;padding:20px}",
        "h1{color:#e94560}",
        ".grid{display:flex;flex-wrap:wrap;gap:12px}",
        ".item{text-align:center;width:260px}",
        ".item img{width:256px;height:256px;border-radius:4px;border:2px solid #333}",
        ".item .score{font-size:14px;margin-top:4px;font-weight:bold}",
        ".high{color:#4caf50}.med{color:#ff9800}.low{color:#f44336}",
        "</style></head><body>",
        f"<h1>Vis Score Distribution — {scene_dir.name}</h1>",
        f"<p>{len(rendered)} samples, sorted by FOV score (high → low)</p>",
        "<div class='grid'>",
    ]

    for score, fname in rendered:
        cls = "high" if score > 1.5 else ("med" if score > 0.5 else "low")
        html_parts.append(
            f"<div class='item'>"
            f"<img src='{fname}'>"
            f"<div class='score {cls}'>Vis = {score:.3f}</div>"
            f"</div>"
        )

    html_parts.append("</div></body></html>")

    html_path = out_dir / "index.html"
    html_path.write_text("\n".join(html_parts))
    print(f"\nDone! HTML at: {html_path}")
    print(f"View at: http://localhost:8889/{html_path.relative_to('/home/user')}")

    simulation_app.close()


if __name__ == "__main__":
    main()
