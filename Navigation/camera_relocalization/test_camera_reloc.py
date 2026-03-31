"""Camera Relocalization env — test script with BFS solution replay.

For each scenario: samples goal + init, computes the optimal BFS path from
init to goal, then replays that path step-by-step, rendering at each position.

Output images (per scenario):
  s00_goal.png          — goal viewpoint
  s00_init.png          — initial viewpoint
  s00_step00_turn_left.png  — BFS solution step 0
  s00_step01_move_forward.png — BFS solution step 1
  ...

Usage:
    PYTHONPATH=/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_contrib:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl:/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_core:/home/user/jingwen/SpatialGym/Navigation \\
    /home/user/isaacsim/python.sh \\
    /home/user/jingwen/SpatialGym/Navigation/camera_relocalization/test_camera_reloc.py \\
    [--scene-usd /path/to/scene.usda] [--num-scenarios 5] [--difficulty 1] [--headless]
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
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
    CameraRelocEnvCfg, CameraRelocVLMEnvCfg,
    _YAW_ANGLES, _FORWARD_DX, _FORWARD_DY,
)
from camera_relocalization.camera_relocalization_env import CameraRelocEnv  # noqa: E402
import math  # noqa: E402

# Strafe directions (same as env)
_STRAFE_LEFT_DX = [_FORWARD_DX[(y + 1) % 4] for y in range(4)]
_STRAFE_LEFT_DY = [_FORWARD_DY[(y + 1) % 4] for y in range(4)]
_STRAFE_RIGHT_DX = [_FORWARD_DX[(y - 1) % 4] for y in range(4)]
_STRAFE_RIGHT_DY = [_FORWARD_DY[(y - 1) % 4] for y in range(4)]


def save_image(img: torch.Tensor | np.ndarray, path: Path) -> None:
    """Save a uint8 (H, W, 3) tensor or array as PNG."""
    if isinstance(img, torch.Tensor):
        arr = img.cpu().numpy()
    else:
        arr = np.asarray(img)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def _draw_fov_overlap(
    walkable: set[tuple[int, int]],
    init_ix: int, init_iy: int, init_yaw: int,
    goal_ix: int, goal_iy: int, goal_yaw: int,
    init_overlap: float,
    out_path: Path,
) -> None:
    """Draw weighted FOV overlap: brightness = distance weight (1/d)."""
    from scene_preprocessor.common.walkable_grid import weighted_visible_cells
    from PIL import ImageDraw

    W_init = weighted_visible_cells(init_ix, init_iy, init_yaw, walkable)
    W_goal = weighted_visible_cells(goal_ix, goal_iy, goal_yaw, walkable)

    if not walkable:
        return

    xs = [c[0] for c in walkable]
    ys = [c[1] for c in walkable]
    ix_min, ix_max = min(xs), max(xs)
    iy_min, iy_max = min(ys), max(ys)

    scale = 14
    pad = 3
    w = (ix_max - ix_min + 1 + 2 * pad) * scale
    h = (iy_max - iy_min + 1 + 2 * pad) * scale
    img = Image.new("RGB", (w, h), (30, 30, 30))
    draw = ImageDraw.Draw(img)

    max_w = 1.0  # max weight for normalization

    for cx, cy in walkable:
        px = (cx - ix_min + pad) * scale
        py = (iy_max - cy + pad) * scale

        wi = W_init.get((cx, cy), 0)
        wg = W_goal.get((cx, cy), 0)

        if (cx, cy) == (init_ix, init_iy):
            color = (255, 80, 80)
        elif (cx, cy) == (goal_ix, goal_iy):
            color = (80, 255, 80)
        elif wi > 0 and wg > 0:
            # Overlap — yellow, brightness by min weight
            b = int(100 + 155 * min(wi, wg) / max_w)
            color = (b, b, 40)
        elif wi > 0:
            # Init only — red, brightness by weight
            b = int(60 + 140 * wi / max_w)
            color = (b, 30, 30)
        elif wg > 0:
            # Goal only — green, brightness by weight
            b = int(60 + 140 * wg / max_w)
            color = (30, b, 30)
        else:
            color = (50, 50, 50)

        draw.rectangle([px + 1, py + 1, px + scale - 2, py + scale - 2], fill=color)

    # Direction arrows
    yaw_angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    for pos, yaw, c in [
        ((init_ix, init_iy), init_yaw, (255, 100, 100)),
        ((goal_ix, goal_iy), goal_yaw, (100, 255, 100)),
    ]:
        angle = yaw_angles[yaw]
        cpx = (pos[0] - ix_min + pad) * scale + scale // 2
        cpy = (iy_max - pos[1] + pad) * scale + scale // 2
        ax = cpx + math.cos(angle) * scale * 2
        ay = cpy - math.sin(angle) * scale * 2
        draw.line([(cpx, cpy), (ax, ay)], fill=c, width=3)

    # Legend
    y0 = 5
    for label, c in [
        ("INIT", (255, 80, 80)), ("GOAL", (80, 255, 80)),
        ("Init FOV", (140, 30, 30)), ("Goal FOV", (30, 140, 30)),
        ("OVERLAP", (200, 200, 40)),
    ]:
        draw.rectangle([5, y0, 15, y0 + 10], fill=c)
        draw.text((20, y0 - 2), label, fill=(220, 220, 220))
        y0 += 14
    draw.text((5, y0 + 5), f"Init overlap: {init_overlap:.1%}", fill=(255, 255, 255))
    draw.text((5, y0 + 18), "(brighter = closer)", fill=(150, 150, 150))

    img.save(out_path)


def _draw_overlap_curve(
    step_overlaps: list[float],
    first_overlap_step: int,
    overlap_auc: float,
    weighted_auc: float,
    path_length: int,
    out_path: Path,
) -> None:
    """Draw cumulative FOV overlap curve using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3))

    steps = list(range(len(step_overlaps)))
    ax.fill_between(steps, step_overlaps, alpha=0.3, color="steelblue")
    ax.plot(steps, step_overlaps, "o-", color="steelblue", markersize=4, linewidth=2)

    # Mark first overlap step
    if first_overlap_step < len(step_overlaps):
        ax.axvline(x=first_overlap_step, color="red", linestyle="--", alpha=0.7,
                    label=f"1st overlap: step {first_overlap_step}")

    ax.set_xlabel("BFS Step")
    ax.set_ylabel("Cumulative Weighted Overlap")
    ax.set_title(
        f"AUC={overlap_auc:.2f}  |  wAUC(\u03b3=0.8)={weighted_auc:.2f}  |  "
        f"{path_length} steps",
        fontsize=10,
    )
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.5, max(len(step_overlaps) - 0.5, 0.5))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def _state_diff_to_action(
    ix: int, iy: int, yaw: int,
    nix: int, niy: int, nyaw: int,
) -> str:
    """Determine the action name that transitions (ix,iy,yaw) → (nix,niy,nyaw)."""
    # Rotation actions (position unchanged)
    if nix == ix and niy == iy:
        delta = (nyaw - yaw) % 4
        if delta == 1:
            return "turn_left"
        elif delta == 3:  # -1 mod 4
            return "turn_right"
        elif delta == 2:
            return "turnaround"
        else:
            return "noop"

    # Translation actions (yaw unchanged) — moves are 2 grid cells (1.0m)
    dix, diy = nix - ix, niy - iy
    if dix == 2 * _FORWARD_DX[yaw] and diy == 2 * _FORWARD_DY[yaw]:
        return "move_forward"
    if dix == -2 * _FORWARD_DX[yaw] and diy == -2 * _FORWARD_DY[yaw]:
        return "move_backward"
    if dix == 2 * _STRAFE_LEFT_DX[yaw] and diy == 2 * _STRAFE_LEFT_DY[yaw]:
        return "strafe_left"
    if dix == 2 * _STRAFE_RIGHT_DX[yaw] and diy == 2 * _STRAFE_RIGHT_DY[yaw]:
        return "strafe_right"
    return "unknown"


def _reconstruct_path_states(
    walkable: set[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]] | None,
    init_ix: int, init_iy: int, init_yaw: int,
    goal_ix: int, goal_iy: int, goal_yaw: int,
) -> list[tuple[int, int, int]]:
    """Get full list of (ix, iy, yaw) states along BFS shortest path."""
    _DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

    start = (init_ix, init_iy, init_yaw)
    goal = (goal_ix, goal_iy, goal_yaw)
    if start == goal:
        return [start]

    parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start: None}
    queue: deque[tuple[int, int, int]] = deque([start])

    while queue:
        ix, iy, yaw = queue.popleft()
        if (ix, iy, yaw) == goal:
            break

        neighbors: list[tuple[int, int, int]] = []
        for a_dx, a_dy in (
            (_FORWARD_DX[yaw], _FORWARD_DY[yaw]),
            (-_FORWARD_DX[yaw], -_FORWARD_DY[yaw]),
            (_STRAFE_LEFT_DX[yaw], _STRAFE_LEFT_DY[yaw]),
            (_STRAFE_RIGHT_DX[yaw], _STRAFE_RIGHT_DY[yaw]),
        ):
            mid_ix, mid_iy = ix + a_dx, iy + a_dy
            nix, niy = ix + 2 * a_dx, iy + 2 * a_dy
            if adjacency is not None:
                d_idx = _DIR_MAP.get((a_dx, a_dy))
                adj1 = adjacency.get((ix, iy))
                adj2 = adjacency.get((mid_ix, mid_iy))
                if (d_idx is not None
                        and adj1 is not None and adj1[d_idx]
                        and adj2 is not None and adj2[d_idx]):
                    neighbors.append((nix, niy, yaw))
            else:
                if (mid_ix, mid_iy) in walkable and (nix, niy) in walkable:
                    neighbors.append((nix, niy, yaw))
        for delta in (1, -1, 2):
            neighbors.append((ix, iy, (yaw + delta) % 4))

        for state in neighbors:
            if state not in parent:
                parent[state] = (ix, iy, yaw)
                queue.append(state)

    if goal not in parent:
        return [start]

    path: list[tuple[int, int, int]] = []
    cur: tuple[int, int, int] | None = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def bfs_path(
    walkable: set[tuple[int, int]],
    init_ix: int, init_iy: int, init_yaw: int,
    goal_ix: int, goal_iy: int, goal_yaw: int,
    adjacency: dict[tuple[int, int], list[int]] | None = None,
) -> tuple[list[str], list[tuple[int, int, int]]]:
    """BFS shortest path from init to goal.

    Returns:
        Tuple of (action_names, path_states).
        path_states includes start and all subsequent states.
    """
    _DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

    start = (init_ix, init_iy, init_yaw)
    goal = (goal_ix, goal_iy, goal_yaw)
    if start == goal:
        return [], [start]

    parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start: None}
    queue: deque[tuple[int, int, int]] = deque([start])

    while queue:
        ix, iy, yaw = queue.popleft()
        if (ix, iy, yaw) == goal:
            break

        neighbors: list[tuple[int, int, int]] = []
        for a_dx, a_dy in (
            (_FORWARD_DX[yaw], _FORWARD_DY[yaw]),
            (-_FORWARD_DX[yaw], -_FORWARD_DY[yaw]),
            (_STRAFE_LEFT_DX[yaw], _STRAFE_LEFT_DY[yaw]),
            (_STRAFE_RIGHT_DX[yaw], _STRAFE_RIGHT_DY[yaw]),
        ):
            mid_ix, mid_iy = ix + a_dx, iy + a_dy
            nix, niy = ix + 2 * a_dx, iy + 2 * a_dy
            if adjacency is not None:
                d_idx = _DIR_MAP.get((a_dx, a_dy))
                adj1 = adjacency.get((ix, iy))
                adj2 = adjacency.get((mid_ix, mid_iy))
                if (d_idx is not None
                        and adj1 is not None and adj1[d_idx]
                        and adj2 is not None and adj2[d_idx]):
                    neighbors.append((nix, niy, yaw))
            else:
                if (mid_ix, mid_iy) in walkable and (nix, niy) in walkable:
                    neighbors.append((nix, niy, yaw))
        for delta in (1, -1, 2):
            neighbors.append((ix, iy, (yaw + delta) % 4))

        for state in neighbors:
            if state not in parent:
                parent[state] = (ix, iy, yaw)
                queue.append(state)

    if goal not in parent:
        return [], [start]

    # Reconstruct path states (start → ... → goal)
    path_states: list[tuple[int, int, int]] = []
    cur: tuple[int, int, int] | None = goal
    while cur is not None:
        path_states.append(cur)
        cur = parent[cur]
    path_states.reverse()

    # Convert state transitions to action names
    actions: list[str] = []
    for i in range(1, len(path_states)):
        actions.append(_state_diff_to_action(*path_states[i - 1], *path_states[i]))
    return actions, path_states


def main() -> None:
    scene_usd = args.scene_usd.resolve()
    if not scene_usd.exists():
        raise FileNotFoundError(f"Scene USD not found: {scene_usd}")

    out_dir = scene_usd.parent / "camera_reloc_test"
    out_dir.mkdir(exist_ok=True)
    print(f"[Test] Output dir: {out_dir}")

    print("=" * 70)
    print("Camera Relocalization Env — BFS Trajectory Test")
    print(f"  Scene     : {scene_usd}")
    print(f"  Scenarios : {args.num_scenarios}")
    print(f"  Difficulty: {args.difficulty}")
    print("=" * 70)

    # Auto-detect lighting preset from scene path
    scene_str = str(scene_usd).lower()
    if "internscenes" in scene_str:
        lighting = "internscenes"
    elif "scenesmith" in scene_str:
        lighting = "scenesmith"
    else:
        lighting = "interioragent"

    cfg = CameraRelocEnvCfg()
    cfg.scene_usds = [str(scene_usd)]
    cfg.num_variations = 1
    cfg.num_repeats = 1
    cfg.difficulty = args.difficulty
    cfg.max_episode_steps = 30
    cfg.camera_width = 1024
    cfg.camera_height = 1024
    cfg.lighting = lighting

    env = CameraRelocEnv(cfg)
    vlm_env = env.create_vlm_env()

    print(f"\n[Test] Walkable grid will be built on first reset...")

    for scenario in range(args.num_scenarios):
        print(f"\n{'='*60}")
        print(f"Scenario {scenario}")
        print(f"{'='*60}")

        # Clean old files for this scenario (avoid leftover from previous runs)
        for old in out_dir.glob(f"s{scenario:02d}_*"):
            old.unlink()

        obs, info = vlm_env.reset()
        imgs = obs["image"][0]

        # Get init and goal states
        init_ix = int(env._pos_idx[0, 0].item())
        init_iy = int(env._pos_idx[0, 1].item())
        init_yaw = int(env._yaw_idx[0].item())
        goal_ix = int(env._goal_pos_idx[0, 0].item())
        goal_iy = int(env._goal_pos_idx[0, 1].item())
        goal_yaw = int(env._goal_yaw_idx[0].item())

        cx, cy = env.pos_local(0)
        gx, gy = env.goal_pos_local(0)
        c_yaw = env.yaw_deg(0)
        g_yaw = env.goal_yaw_deg(0)

        print(f"  Goal    : pos=({gx:.1f}, {gy:.1f})  yaw={g_yaw:.0f}°  idx=({goal_ix},{goal_iy},{goal_yaw})")
        print(f"  Initial : pos=({cx:.1f}, {cy:.1f})  yaw={c_yaw:.0f}°  idx=({init_ix},{init_iy},{init_yaw})")

        assert len(imgs) == 2, f"Expected 2 images at reset, got {len(imgs)}"
        save_image(imgs[0], out_dir / f"s{scenario:02d}_goal.png")
        save_image(imgs[1], out_dir / f"s{scenario:02d}_init.png")
        print(f"  Saved: s{scenario:02d}_goal.png + s{scenario:02d}_init.png")

        # Compute BFS solution path (returns actions + path states)
        var_id = int(env._variation_ids[0].item())
        walkable = env._walkable_sets[var_id]
        adj = env._adjacency.get(var_id)
        actions, path_states = bfs_path(walkable, init_ix, init_iy, init_yaw, goal_ix, goal_iy, goal_yaw, adjacency=adj)
        print(f"  BFS solution: {len(actions)} steps → {actions}")

        # Replay BFS path
        for step_i, action in enumerate(actions):
            obs, rewards, terminated, truncated, info = vlm_env.step([action])
            step_imgs = obs["image"][0]
            assert len(step_imgs) == 1, f"Expected 1 image at step, got {len(step_imgs)}"

            px, py = env.pos_local(0)
            p_yaw = env.yaw_deg(0)
            save_image(step_imgs[0], out_dir / f"s{scenario:02d}_step{step_i:02d}_{action}.png")
            print(f"  Step {step_i:02d} [{action:15s}]: pos=({px:.1f},{py:.1f}) yaw={p_yaw:.0f}°")

            if terminated[0] or truncated[0]:
                print("  Episode ended early")
                break

        # Verify final position matches goal
        final_ix = int(env._pos_idx[0, 0].item())
        final_iy = int(env._pos_idx[0, 1].item())
        final_yaw = int(env._yaw_idx[0].item())
        match = (final_ix == goal_ix and final_iy == goal_iy and final_yaw == goal_yaw)
        print(f"  Final state: ({final_ix},{final_iy},{final_yaw})  "
              f"goal: ({goal_ix},{goal_iy},{goal_yaw})  match={match}")

        # Compute FOV difficulty metrics (using same path_states from bfs_path)
        from scene_preprocessor.common.walkable_grid import compute_fov_difficulty
        fov_metrics = compute_fov_difficulty(
            path_states, goal_ix, goal_iy, goal_yaw, walkable,
        )
        print(f"  FOV metrics: init_overlap={fov_metrics['init_overlap']:.2f} "
              f"AUC={fov_metrics['overlap_auc']:.2f} "
              f"wAUC(γ=0.8)={fov_metrics['weighted_auc']:.2f} "
              f"first_overlap={fov_metrics['first_overlap_step']} "
              f"turns={fov_metrics['num_turns']}")

        # Generate FOV overlap map (weighted)
        _draw_fov_overlap(
            walkable, init_ix, init_iy, init_yaw,
            goal_ix, goal_iy, goal_yaw,
            fov_metrics["init_overlap"],
            out_dir / f"s{scenario:02d}_fov.png",
        )
        # Generate overlap curve
        if fov_metrics["step_overlaps"]:
            _draw_overlap_curve(
                fov_metrics["step_overlaps"],
                fov_metrics["first_overlap_step"],
                fov_metrics["overlap_auc"],
                fov_metrics["weighted_auc"],
                fov_metrics["path_length"],
                out_dir / f"s{scenario:02d}_curve.png",
            )

    env.close()

    # ── Generate index.html for viewing via HTTP server ──────────────────────
    _generate_viewer_html(out_dir, scene_usd.stem, args.difficulty)

    print(f"\n[Done] {args.num_scenarios} scenarios tested.")
    print(f"  Images saved to: {out_dir}")
    print(f"  View at: http://localhost:8900{str(out_dir).replace('/home/user/jingwen', '')}/index.html")


def _generate_viewer_html(out_dir: Path, scene_name: str, difficulty: int) -> None:
    """Auto-generate an index.html that displays all test images."""
    pngs = sorted(f.name for f in out_dir.glob("s*.png"))

    # Group by scenario
    scenarios: dict[int, dict[str, str]] = {}
    for fname in pngs:
        m = __import__("re").match(r"^s(\d+)_(.+)\.png$", fname)
        if not m:
            continue
        sid = int(m.group(1))
        label = m.group(2)
        if sid not in scenarios:
            scenarios[sid] = {}
        scenarios[sid][label] = fname

    # Build HTML
    rows = []
    for sid in sorted(scenarios):
        sc = scenarios[sid]
        step_keys = sorted(k for k in sc if k.startswith("step"))
        step_count = len(step_keys)

        imgs_html = ""
        if "goal" in sc:
            imgs_html += f'<div class="ib goal"><div class="lb">GOAL</div><img src="{sc["goal"]}"></div>\n'
        if "init" in sc:
            imgs_html += f'<div class="ib init"><div class="lb">INIT</div><img src="{sc["init"]}"></div>\n'
        if step_keys:
            imgs_html += '<div class="arr">\u2192</div>\n'
        for sk in step_keys:
            m2 = __import__("re").match(r"^step(\d+)_(.+)$", sk)
            sn = m2.group(1) if m2 else "?"
            act = m2.group(2) if m2 else sk
            imgs_html += f'<div class="ib step"><div class="lb">{sn}: {act}</div><img src="{sc[sk]}"></div>\n'

        # FOV overlap map + curve
        fov_html = ""
        if "fov" in sc or "curve" in sc:
            fov_html = '<div class="fov-row" style="display:flex;gap:10px;margin-top:8px;align-items:flex-start">'
            if "fov" in sc:
                fov_html += f'<img src="{sc["fov"]}" style="max-height:280px">'
            if "curve" in sc:
                fov_html += f'<img src="{sc["curve"]}" style="max-height:280px">'
            fov_html += "</div>"

        rows.append(f"""<div class="sc">
<h2>Scenario {sid}</h2>
<div class="meta">BFS solution: {step_count} steps</div>
<div class="imgs">{imgs_html}</div>
{fov_html}
</div>""")

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{scene_name} - Camera Reloc Test</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:system-ui;background:#111;color:#ddd;padding:24px}}
h1{{font-size:22px;margin-bottom:4px}}
.sub{{font-size:13px;color:#888;margin-bottom:24px}}
.sc{{margin-bottom:28px;padding:14px;background:#1a1a1a;border:1px solid #333;border-radius:8px}}
.sc h2{{font-size:15px;color:#7af;margin-bottom:4px}}
.meta{{font-size:12px;color:#777;margin-bottom:10px}}
.imgs{{display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start}}
.ib{{text-align:center}}
.ib .lb{{font-size:11px;margin-bottom:2px;font-weight:600}}
.ib img{{width:200px;height:200px;object-fit:cover;border-radius:4px;cursor:pointer;transition:transform .25s}}
.ib img:hover{{transform:scale(1.8);z-index:100;position:relative}}
.goal .lb{{color:#4a4}} .goal img{{border:3px solid #4a4}}
.init .lb{{color:#e44}} .init img{{border:3px solid #e44}}
.step .lb{{color:#88c}} .step img{{border:2px solid #448}}
.arr{{display:flex;align-items:center;color:#555;font-size:26px;margin-top:14px}}
</style></head><body>
<h1>{scene_name} - Camera Relocalization Test</h1>
<div class="sub">Difficulty: {difficulty} | {len(scenarios)} scenarios | 1024x1024</div>
{"".join(rows)}
</body></html>"""

    (out_dir / "index.html").write_text(html)
    print(f"[Test] Generated {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
    simulation_app.close()
