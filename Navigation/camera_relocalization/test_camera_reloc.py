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
parser.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory (default: scene_usd.parent/camera_reloc_d{difficulty}).")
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

# Direction index mapping for adjacency
_DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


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
    path_states: list[tuple[int, int, int]],
    out_path: Path,
    *,
    room_cells: set[tuple[int, int]] | None = None,
    height_map: dict[tuple[int, int], float] | None = None,
    camera_height: float = 1.6,
    grid_step: float = 0.25,
) -> None:
    """Draw weighted FOV overlap with BFS path overlay."""
    from scene_preprocessor.common.walkable_grid import weighted_visible_cells
    from PIL import ImageDraw

    fov_kw: dict = {}
    if room_cells is not None and height_map is not None:
        fov_kw = dict(room_cells=room_cells, height_map=height_map,
                      camera_height=camera_height, grid_step=grid_step)

    W_init = weighted_visible_cells(init_ix, init_iy, init_yaw, walkable, **fov_kw)
    W_goal = weighted_visible_cells(goal_ix, goal_iy, goal_yaw, walkable, **fov_kw)

    # Use room_cells for drawing if available (shows furniture cells too)
    draw_cells = room_cells if room_cells else walkable
    if not draw_cells:
        return

    xs = [c[0] for c in draw_cells]
    ys = [c[1] for c in draw_cells]
    ix_min, ix_max = min(xs), max(xs)
    iy_min, iy_max = min(ys), max(ys)

    scale = 14
    pad = 3
    w = (ix_max - ix_min + 1 + 2 * pad) * scale
    h = (iy_max - iy_min + 1 + 2 * pad) * scale
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    max_w = 1.0  # max weight for normalization

    for cx, cy in draw_cells:
        px = (cx - ix_min + pad) * scale
        py = (iy_max - cy + pad) * scale
        is_walkable = (cx, cy) in walkable

        wi = W_init.get((cx, cy), 0)
        wg = W_goal.get((cx, cy), 0)

        # Base color: light gray for room cells, darker gray for walkable
        if is_walkable:
            base = (200, 200, 200)
        else:
            base = (230, 230, 230)

        # Overlay FOV as tint on top of base
        r, g, b = base
        alpha = 0.75  # FOV overlay strength
        if wi > 0 and wg > 0:
            # Overlap — yellow/orange
            strength = min(wi, wg) / max_w
            a = alpha * min(strength * 2, 1.0)
            r = int(r * (1 - a) + 240 * a)
            g = int(g * (1 - a) + 180 * a)
            b = int(b * (1 - a) + 20 * a)
        elif wi > 0:
            # Init FOV — red
            a = alpha * min(wi / max_w * 2, 1.0)
            r = int(r * (1 - a) + 230 * a)
            g = int(g * (1 - a) + 60 * a)
            b = int(b * (1 - a) + 60 * a)
        elif wg > 0:
            # Goal FOV — green
            a = alpha * min(wg / max_w * 2, 1.0)
            r = int(r * (1 - a) + 40 * a)
            g = int(g * (1 - a) + 200 * a)
            b = int(b * (1 - a) + 40 * a)

        # Override for init/goal position markers
        if (cx, cy) == (init_ix, init_iy):
            r, g, b = 220, 50, 50
        elif (cx, cy) == (goal_ix, goal_iy):
            r, g, b = 30, 180, 30

        color = (r, g, b)
        draw.rectangle([px + 1, py + 1, px + scale - 2, py + scale - 2], fill=color)

    # Draw BFS path (dark dots + connecting lines)
    path_positions = [(s[0], s[1]) for s in path_states]
    unique_path = [path_positions[0]]
    for p in path_positions[1:]:
        if p != unique_path[-1]:
            unique_path.append(p)

    for i, (px_pos, py_pos) in enumerate(unique_path):
        cpx = (px_pos - ix_min + pad) * scale + scale // 2
        cpy = (iy_max - py_pos + pad) * scale + scale // 2
        r = 3
        draw.ellipse([cpx - r, cpy - r, cpx + r, cpy + r], fill=(40, 40, 40))
        if i > 0:
            ppx = (unique_path[i - 1][0] - ix_min + pad) * scale + scale // 2
            ppy = (iy_max - unique_path[i - 1][1] + pad) * scale + scale // 2
            draw.line([(ppx, ppy), (cpx, cpy)], fill=(60, 60, 60), width=2)

    # Direction arrows for init and goal
    yaw_angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    for pos, yaw, c in [
        ((init_ix, init_iy), init_yaw, (200, 40, 40)),
        ((goal_ix, goal_iy), goal_yaw, (20, 150, 20)),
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
        ("INIT", (220, 50, 50)), ("GOAL", (30, 180, 30)),
        ("Init FOV", (212, 146, 146)), ("Goal FOV", (137, 200, 137)),
        ("OVERLAP", (217, 191, 118)), ("Path", (40, 40, 40)),
        ("Walkable", (200, 200, 200)), ("Room", (230, 230, 230)),
    ]:
        draw.rectangle([5, y0, 15, y0 + 10], fill=c)
        draw.text((20, y0 - 2), label, fill=(30, 30, 30))
        y0 += 14
    draw.text((5, y0 + 5), f"Init overlap: {init_overlap:.1%}", fill=(255, 255, 255))

    img.save(out_path)


def _draw_overlap_curve(
    coverage_curve: list[float],
    relevance_curve: list[float],
    first_overlap_step: int,
    weighted_cov_auc: float,
    weighted_rel_auc: float,
    difficulty_score: float,
    path_length: int,
    out_path: Path,
) -> None:
    """Draw coverage + relevance curves using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))

    steps = list(range(len(coverage_curve)))

    # Coverage curve (cumulative, monotonically increasing)
    ax.fill_between(steps, coverage_curve, alpha=0.15, color="steelblue")
    ax.plot(steps, coverage_curve, "o-", color="steelblue", markersize=3,
            linewidth=2, label=f"Coverage wAUC={weighted_cov_auc:.2f}")

    # Relevance curve (per-step, can go up and down)
    ax.fill_between(steps, relevance_curve, alpha=0.1, color="orange")
    ax.plot(steps, relevance_curve, "s-", color="darkorange", markersize=3,
            linewidth=1.5, alpha=0.8, label=f"Relevance wAUC={weighted_rel_auc:.2f}")

    # Mark first overlap step
    if first_overlap_step < len(coverage_curve):
        ax.axvline(x=first_overlap_step, color="red", linestyle="--", alpha=0.5,
                    label=f"1st overlap: step {first_overlap_step}")

    ax.set_xlabel("BFS Step")
    ax.set_ylabel("Weighted Overlap")
    ax.set_title(
        f"D = {difficulty_score:.1f}  |  {path_length} steps",
        fontsize=11, fontweight="bold",
    )
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.5, max(len(coverage_curve) - 0.5, 0.5))
    ax.legend(fontsize=7, loc="lower right")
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

    # Forward only — moves are 2 grid cells (1.0m)
    dix, diy = nix - ix, niy - iy
    if dix == 2 * _FORWARD_DX[yaw] and diy == 2 * _FORWARD_DY[yaw]:
        return "move_forward"
    return "unknown"


def bfs_path(
    walkable: set[tuple[int, int]],
    init_ix: int, init_iy: int, init_yaw: int,
    goal_ix: int, goal_iy: int, goal_yaw: int,
    adjacency: dict[tuple[int, int], list[int]] | None = None,
) -> tuple[list[str], list[tuple[int, int, int]]]:
    """Forward-only BFS shortest path from init to goal.

    Returns:
        Tuple of (action_names, path_states).
        path_states includes start and all subsequent states.
    """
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

        # Forward only (2-cell move)
        a_dx, a_dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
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

        # Turns
        for delta in (1, -1, 2):
            neighbors.append((ix, iy, (yaw + delta) % 4))

        for state in neighbors:
            if state not in parent:
                parent[state] = (ix, iy, yaw)
                queue.append(state)

    if goal not in parent:
        return [], [start]

    path_states: list[tuple[int, int, int]] = []
    cur: tuple[int, int, int] | None = goal
    while cur is not None:
        path_states.append(cur)
        cur = parent[cur]
    path_states.reverse()

    actions: list[str] = []
    for i in range(1, len(path_states)):
        actions.append(_state_diff_to_action(*path_states[i - 1], *path_states[i]))
    return actions, path_states


def main() -> None:
    scene_usd = args.scene_usd.resolve()
    if not scene_usd.exists():
        raise FileNotFoundError(f"Scene USD not found: {scene_usd}")

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    else:
        out_dir = scene_usd.parent / f"camera_reloc_d{args.difficulty}"
    out_dir.mkdir(parents=True, exist_ok=True)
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
    cfg.max_episode_steps = 60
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
            if len(step_imgs) != 1:
                print(f"  [WARN] Got {len(step_imgs)} images at step (episode auto-reset?), stopping replay")
                break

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
        fov_3d_kw: dict = {}
        rc = env._room_cells.get(var_id)
        hm = env._height_maps.get(var_id)
        if rc and hm:
            fov_3d_kw = dict(
                room_cells=rc, height_map=hm,
                camera_height=env.cfg.nav_height,
                grid_step=env._grid_step,
            )
        fov_metrics = compute_fov_difficulty(
            path_states, goal_ix, goal_iy, goal_yaw, walkable, **fov_3d_kw,
        )
        print(f"  FOV: cov_wAUC={fov_metrics['weighted_coverage_auc']:.2f} "
              f"rel_wAUC={fov_metrics['weighted_relevance_auc']:.2f} "
              f"D={fov_metrics['difficulty_score']:.1f} "
              f"first_overlap={fov_metrics['first_overlap_step']} "
              f"path={fov_metrics['path_length']} turns={fov_metrics['num_turns']}")

        # Generate FOV overlap map (weighted) with BFS path overlay
        _draw_fov_overlap(
            walkable, init_ix, init_iy, init_yaw,
            goal_ix, goal_iy, goal_yaw,
            fov_metrics["init_overlap"],
            path_states,
            out_dir / f"s{scenario:02d}_fov.png",
            room_cells=rc, height_map=hm,
            camera_height=env.cfg.nav_height,
            grid_step=env._grid_step,
        )
        # Generate overlap curve (coverage + relevance)
        if fov_metrics["coverage_curve"]:
            _draw_overlap_curve(
                fov_metrics["coverage_curve"],
                fov_metrics["relevance_curve"],
                fov_metrics["first_overlap_step"],
                fov_metrics["weighted_coverage_auc"],
                fov_metrics["weighted_relevance_auc"],
                fov_metrics["difficulty_score"],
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
