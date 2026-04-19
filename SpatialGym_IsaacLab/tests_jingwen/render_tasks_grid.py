"""Render N goal/init pairs per scene as labeled 4×6 grids.

For each scene in ``--grid-scenes``, samples N (goal, init) pairs from
``difficulty_scores.json`` at the requested difficulty, renders 2N viewpoints
in a batched pass, and composes a 4×6 grid (24 cells):

    Row 0: GOAL 0-5    Row 1: INIT 0-5
    Row 2: GOAL 6-11   Row 3: INIT 6-11

All scenes in ``--scene-ids`` are instantiated in the sim so their lights
(e.g. interioragent's HDRI DomeLight) still illuminate the stage, even if
only a subset of them produces grids.

Usage:
    /home/user/isaacsim/python.sh render_tasks_grid.py \\
        --scene-ids kujiale_0003 10038 scene_047 \\
        --grid-scenes 10038 scene_047 \\
        --out-dir /tmp/spatialgym_grids
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=str,
                    default="/home/user/jingwen/Data/manifest_test_mixed.json")
parser.add_argument("--scene-ids", type=str, nargs="+",
                    default=["kujiale_0003", "10038", "scene_047"],
                    help="Scenes to instantiate (all contribute to lighting).")
parser.add_argument("--grid-scenes", type=str, nargs="+",
                    default=["10038", "scene_047"],
                    help="Subset of --scene-ids to render grids for.")
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--n-tasks", type=int, default=12)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids"))
parser.add_argument("--thumb", type=int, default=320)
parser.add_argument("--gutter", type=int, default=10)
parser.add_argument("--camera-res", type=int, default=512)
parser.add_argument("--gutter-color", type=str, default="white",
                    choices=["white", "black"])
parser.add_argument("--scope-lights", action="store_true",
                    help="Restrict each DomeLight/DistantLight to its own env "
                         "via USD lightLink collection (prevents cross-scene "
                         "light pollution).")

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

app = AppLauncher(args).app

# ── post-launch imports ──
import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import spatial_gym.environmental  # noqa: F401

DIFF_RANGES = {1: (0.0, 5.0), 2: (5.0, 10.0), 3: (10.0, 50.0)}


def build_subset_manifest(manifest_path: str, scene_ids: list[str]) -> str:
    """Write a tmp manifest containing only ``scene_ids`` (in order).

    USD paths are rewritten to absolute so they resolve when the manifest
    lives in a tmp directory.
    """
    raw = json.loads(Path(manifest_path).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    missing = [sid for sid in scene_ids if sid not in by_id]
    if missing:
        raise ValueError(f"Scenes not in manifest {manifest_path}: {missing}")

    selected = [dict(by_id[sid]) for sid in scene_ids]
    orig_dir = Path(manifest_path).resolve().parent
    for s in selected:
        if not Path(s["usd"]).is_absolute():
            s["usd"] = str((orig_dir / s["usd"]).resolve())

    tmp_dir = Path(tempfile.mkdtemp(prefix="render_grid_"))
    out = tmp_dir / "subset.json"
    out.write_text(json.dumps({"scenes": selected}))
    return str(out)


def sample_pairs(diff_path: str, difficulty: int, n: int, seed: int) -> list[dict]:
    data = json.loads(Path(diff_path).read_text())
    d_min, d_max = DIFF_RANGES[difficulty]
    matching = [p for p in data.get("pairs", []) if d_min <= p["d"] <= d_max]
    if len(matching) < n:
        raise RuntimeError(
            f"only {len(matching)} pairs at d={difficulty} in {diff_path}, need {n}"
        )
    return random.Random(seed).sample(matching, n)


def compose_grid(goals: np.ndarray, inits: np.ndarray, thumb: int, gutter: int,
                 gutter_color: str, title: str) -> Image.Image:
    assert goals.shape[0] == 12 and inits.shape[0] == 12, "need 12 goal + 12 init"
    cols, rows = 6, 4
    label_h = 22
    cell_h = thumb + label_h
    title_h = 28
    w = cols * thumb + (cols + 1) * gutter
    h = rows * cell_h + (rows + 1) * gutter + title_h

    bg_fill = (255, 255, 255) if gutter_color == "white" else (0, 0, 0)
    fg_title = (0, 0, 0) if gutter_color == "white" else (255, 255, 255)
    bg = Image.new("RGB", (w, h), bg_fill)
    draw = ImageDraw.Draw(bg)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        title_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    draw.text((gutter, 6), title, fill=fg_title, font=title_font)

    goal_color = (30, 120, 40)   # green
    init_color = (30, 80, 160)   # blue

    def paste(row: int, col: int, img: np.ndarray, label: str, tag_rgb):
        x = gutter + col * (thumb + gutter)
        y = title_h + gutter + row * (cell_h + gutter)
        im = Image.fromarray(img.astype(np.uint8)).resize(
            (thumb, thumb), Image.LANCZOS)
        bg.paste(im, (x, y))
        draw.rectangle([x, y + thumb, x + thumb, y + thumb + label_h],
                       fill=tag_rgb)
        draw.text((x + 6, y + thumb + 3), label,
                  fill=(255, 255, 255), font=font)

    for i in range(6):
        paste(0, i, goals[i],     f"GOAL {i}",      goal_color)
        paste(1, i, inits[i],     f"INIT {i}",      init_color)
        paste(2, i, goals[i + 6], f"GOAL {i + 6}",  goal_color)
        paste(3, i, inits[i + 6], f"INIT {i + 6}",  init_color)

    return bg


def write_poses(env, scene_idx_in_env: int, n: int, pairs: list[dict],
                key: str) -> None:
    """Write goal or init poses to env slot [scene_idx_in_env*n : +n]."""
    base = scene_idx_in_env * n
    for i, pair in enumerate(pairs):
        x, y, yaw = pair[key]
        env._pos_idx[base + i, 0] = x
        env._pos_idx[base + i, 1] = y
        env._yaw_idx[base + i] = yaw


def render_pass(env) -> np.ndarray:
    env._write_camera_poses()
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    return env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()


def main() -> None:
    subset_manifest = build_subset_manifest(args.manifest, args.scene_ids)
    manifest_data = json.loads(Path(subset_manifest).read_text())
    scenes = manifest_data["scenes"]

    pairs_per_scene: dict[str, list[dict]] = {
        s["id"]: sample_pairs(
            s["difficulty_scores"], args.difficulty, args.n_tasks, args.seed)
        for s in scenes
    }

    grid_ids = args.grid_scenes
    unknown = [g for g in grid_ids if g not in {s["id"] for s in scenes}]
    if unknown:
        raise ValueError(f"--grid-scenes not in --scene-ids: {unknown}")

    # ── build env ──
    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
        CameraRelocEnvCfg,
    )

    cfg = CameraRelocEnvCfg()
    cfg.manifest = subset_manifest
    cfg.difficulty = args.difficulty
    cfg.num_variations = len(scenes)
    cfg.num_repeats = args.n_tasks
    cfg.camera_width = args.camera_res
    cfg.camera_height = args.camera_res
    cfg.seed = args.seed

    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()  # loads walkable grid + warms up RTX

    if args.scope_lights:
        import omni.usd
        from pxr import Usd, UsdLux
        stage = omni.usd.get_context().get_stage()
        scoped = 0
        for prim in stage.Traverse():
            type_name = prim.GetTypeName()
            if type_name not in ("DomeLight", "DistantLight"):
                continue
            path = str(prim.GetPath())
            parts = path.split("/")
            # /World/envs/env_<i>/...  -> parts[1]=World, [2]=envs, [3]=env_<i>
            if len(parts) < 4 or parts[1] != "World" or parts[2] != "envs":
                continue
            env_root = f"/World/envs/{parts[3]}"
            light_api = UsdLux.LightAPI(prim)
            coll = light_api.GetLightLinkCollectionAPI()
            coll.CreateIncludesRel().SetTargets([env_root])
            coll.CreateExcludesRel().SetTargets([])
            coll.CreateExpansionRuleAttr().Set(Usd.Tokens.expandPrims)
            scoped += 1
        print(f"[scope-lights] restricted {scoped} Dome/Distant lights to their env")

    n = args.n_tasks
    id_to_var = {s["id"]: v for v, s in enumerate(scenes)}

    # ── pass 1: goals ──
    for sid in grid_ids:
        write_poses(env, id_to_var[sid], n, pairs_per_scene[sid], "goal")
    # also write dummy (any valid) poses to non-grid envs so the renderer
    # stays consistent — leave them where they are from reset()
    goal_rgb = render_pass(env)

    # ── pass 2: inits ──
    for sid in grid_ids:
        write_poses(env, id_to_var[sid], n, pairs_per_scene[sid], "init")
    init_rgb = render_pass(env)

    env.close()

    # ── compose + save grids ──
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sid in grid_ids:
        v = id_to_var[sid]
        s, e = v * n, v * n + n
        grid = compose_grid(
            goal_rgb[s:e], init_rgb[s:e],
            thumb=args.thumb, gutter=args.gutter,
            gutter_color=args.gutter_color,
            title=f"{sid}  (difficulty={args.difficulty}, {n} tasks)",
        )
        out = args.out_dir / f"grid_{sid}.png"
        grid.save(out)
        print(f"[SAVED] {out}  ({grid.size[0]}×{grid.size[1]})")

    rel = str(args.out_dir).replace("/home/user/", "")
    print(f"\nView via http://localhost:8889/{rel}/")

    app.close()


if __name__ == "__main__":
    main()
