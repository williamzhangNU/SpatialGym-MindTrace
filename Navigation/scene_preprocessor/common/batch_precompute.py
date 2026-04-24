"""All-in-one scene preprocessing pipeline.

For each scene: generates walkable grid, difficulty scores, and visualization.

Output per scene::

    scene_dir/
    ├── walkable_cells.json      ← grid + adjacency + height_map + room_cells
    ├── difficulty_scores.json   ← all (init, goal) pairs with D scores
    └── walkable_grid.png        ← walkable area visualization

Usage::

    # All scenes under a directory (auto-detect dataset types)
    python3 batch_precompute.py --data-dir /path/to/test_subset

    # Specific dataset type only
    python3 batch_precompute.py --data-dir /path/to/dataset --dataset-type internscenes-gen

    # Control parallelism
    python3 batch_precompute.py --data-dir /path/to/test_subset --scene-workers 4

    # Force regenerate even if files exist
    python3 batch_precompute.py --data-dir /path/to/test_subset --force
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from precompute_difficulty import precompute_difficulty
from walkable_grid import process_scene, load_walkable_cells


# Room colors for walkable grid visualization
_ROOM_PALETTE = [
    (100, 160, 220), (220, 120, 100), (100, 200, 140), (200, 170, 80),
    (170, 120, 200), (80, 190, 200), (220, 140, 180), (140, 180, 100),
    (200, 130, 60), (120, 140, 220),
]
_DOOR_COLOR = (255, 220, 0)
_NON_WALKABLE_COLOR = (80, 80, 80)


def _generate_walkable_png(scene_dir: Path) -> None:
    """Generate walkable_grid.png from walkable_cells.json."""
    wj = scene_dir / "walkable_cells.json"
    if not wj.exists():
        return

    from PIL import Image, ImageDraw

    step_val, cells_list, walkable, room_ids, adjacency, \
        components, height_map, room_cells = load_walkable_cells(wj)

    all_cells = room_cells | walkable
    if not all_cells:
        return

    xs = [c[0] for c in all_cells]
    ys = [c[1] for c in all_cells]
    ix_min, ix_max = min(xs), max(xs)
    iy_min, iy_max = min(ys), max(ys)

    scale = 10
    pad = 2
    w = (ix_max - ix_min + 1 + 2 * pad) * scale
    h = (iy_max - iy_min + 1 + 2 * pad) * scale
    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Identify door bridge cells (walkable cells with ≥2 room IDs)
    door_cells = {
        (cx, cy) for cx, cy in walkable
        if len(room_ids.get((cx, cy), [])) >= 2
    }

    for cx, cy in all_cells:
        px = (cx - ix_min + pad) * scale
        py = (iy_max - cy + pad) * scale
        if (cx, cy) not in walkable:
            color = _NON_WALKABLE_COLOR
        elif (cx, cy) in door_cells:
            color = _DOOR_COLOR
        else:
            rid = room_ids.get((cx, cy), [0])[0]
            color = _ROOM_PALETTE[rid % len(_ROOM_PALETTE)]
        draw.rectangle([px + 1, py + 1, px + scale - 2, py + scale - 2], fill=color)

    # Legend
    all_rids: set[int] = set()
    for rids in room_ids.values():
        all_rids.update(rids)
    y0 = 5
    for rid in sorted(all_rids):
        c = _ROOM_PALETTE[rid % len(_ROOM_PALETTE)]
        draw.rectangle([5, y0, 15, y0 + 10], fill=c)
        draw.text((20, y0 - 2), f"Room {rid}", fill=(220, 220, 220))
        y0 += 14
    draw.rectangle([5, y0, 15, y0 + 10], fill=_DOOR_COLOR)
    draw.text((20, y0 - 2), "Door bridge", fill=(220, 220, 220))
    y0 += 14
    draw.rectangle([5, y0, 15, y0 + 10], fill=_NON_WALKABLE_COLOR)
    draw.text((20, y0 - 2), "Non-walkable", fill=(220, 220, 220))

    img.save(scene_dir / "walkable_grid.png")


def find_all_scenes(data_dir: Path) -> list[tuple[Path, str]]:
    """Find all scenes under data_dir, auto-detecting dataset type."""
    scenes: list[tuple[Path, str]] = []

    # InteriorAgent: has rooms.json
    for p in sorted(data_dir.rglob("rooms.json")):
        scenes.append((p.parent, "interioragent"))

    # InternScenes: has StructureMesh/boundary_points.json
    for p in sorted(data_dir.rglob("StructureMesh/boundary_points.json")):
        scenes.append((p.parent.parent, "internscenes-gen"))

    # SceneSmith: has room_geometry/ + combined_house/house.dmd.yaml
    for p in sorted(data_dir.rglob("room_geometry")):
        if p.is_dir() and (p.parent / "combined_house" / "house.dmd.yaml").exists():
            scenes.append((p.parent, "scenesmith"))

    # Deduplicate by scene_dir
    seen: set[Path] = set()
    unique: list[tuple[Path, str]] = []
    for sd, dt in scenes:
        if sd not in seen:
            seen.add(sd)
            unique.append((sd, dt))
    return unique


def run_scene(args: tuple) -> tuple[str, int, float, str]:
    """Run full pipeline for one scene.

    Returns (name, n_pairs, elapsed, status_message).
    """
    scene_dir, dataset_type, step, camera_height, h_fov, v_fov, \
        move_step, min_fov, force = args
    t0 = time.time()
    status_parts: list[str] = []

    # Step 1: Walkable grid
    wj = scene_dir / "walkable_cells.json"
    if force or not wj.exists():
        n_cells = process_scene(scene_dir, step, dataset_type)
        if n_cells <= 0:
            return scene_dir.name, 0, time.time() - t0, "SKIP (no walkable cells)"
        status_parts.append(f"grid={n_cells}")
    else:
        status_parts.append("grid=cached")

    # Step 2: Difficulty scores
    dj = scene_dir / "difficulty_scores.json"
    if force or not dj.exists():
        n_pairs = precompute_difficulty(
            scene_dir,
            camera_height=camera_height,
            h_fov_deg=h_fov,
            v_fov_deg=v_fov,
            move_step=move_step,
            min_fov_score=min_fov,
        )
        n_pairs = max(n_pairs, 0)
        status_parts.append(f"pairs={n_pairs:,}")
    else:
        with open(dj) as f:
            n_pairs = json.load(f)["stats"]["n_pairs"]
        status_parts.append(f"pairs=cached({n_pairs:,})")

    # Step 3: Walkable grid PNG
    png = scene_dir / "walkable_grid.png"
    if force or not png.exists():
        try:
            _generate_walkable_png(scene_dir)
            status_parts.append("png=ok")
        except Exception as e:
            status_parts.append(f"png=ERR({e})")
    else:
        status_parts.append("png=cached")

    elapsed = time.time() - t0
    return scene_dir.name, n_pairs, elapsed, " | ".join(status_parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="All-in-one scene preprocessing: walkable grid + difficulty scores + visualization.",
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Root directory containing scene data.")
    parser.add_argument("--dataset-type", type=str, default=None,
                        choices=["interioragent", "internscenes-gen", "scenesmith"],
                        help="Filter to specific dataset type (default: auto-detect all).")
    parser.add_argument("--scene-workers", type=int, default=4,
                        help="Number of scenes to process in parallel (default: 4).")
    parser.add_argument("--step", type=float, default=0.25,
                        help="Grid cell size in metres (default: 0.25).")
    parser.add_argument("--camera-height", type=float, default=1.6)
    parser.add_argument("--h-fov", type=float, default=90.0)
    parser.add_argument("--v-fov", type=float, default=90.0)
    parser.add_argument("--move-step", type=float, default=0.5)
    parser.add_argument("--min-fov-score", type=float, default=150.0)
    parser.add_argument("--force", action="store_true",
                        help="Force regenerate even if output files exist.")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    all_scenes = find_all_scenes(data_dir)

    if args.dataset_type:
        all_scenes = [(sd, dt) for sd, dt in all_scenes if dt == args.dataset_type]

    if not all_scenes:
        print(f"No scenes found under {data_dir}")
        return

    n_ia = sum(1 for _, dt in all_scenes if dt == "interioragent")
    print(f"Found {len(all_scenes)} scenes under {data_dir}")
    for sd, dt in all_scenes:
        print(f"  {sd.relative_to(data_dir)} ({dt})")
    if n_ia > 0:
        try:
            from pxr import Usd  # noqa: F401
        except ImportError:
            print(f"\n  ⚠ WARNING: {n_ia} InteriorAgent scene(s) detected but pxr not available.")
            print(f"    InteriorAgent requires pxr for obstacle height extraction.")
            print(f"    Run with IsaacSim Python for full accuracy, or results will lack height data.")

    # Build task args
    tasks = [
        (sd, dt, args.step, args.camera_height, args.h_fov, args.v_fov,
         args.move_step, args.min_fov_score, args.force)
        for sd, dt in all_scenes
    ]

    print(f"\nProcessing with {args.scene_workers} workers...\n")
    t0 = time.time()
    total_pairs = 0
    results: list[tuple[str, int, float, str]] = []

    if args.scene_workers <= 1:
        for task in tasks:
            name, n, elapsed, status = run_scene(task)
            results.append((name, n, elapsed, status))
            total_pairs += n
            print(f"  ✓ {name}: {status} ({elapsed:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=args.scene_workers) as executor:
            futures = {executor.submit(run_scene, t): t[0].name for t in tasks}
            for future in as_completed(futures):
                name, n, elapsed, status = future.result()
                results.append((name, n, elapsed, status))
                total_pairs += n
                print(f"  ✓ {name}: {status} ({elapsed:.1f}s)")

    total_time = time.time() - t0

    print(f"\n{'='*60}")
    print(f"DONE: {len(results)} scenes, {total_pairs:,} total pairs")
    print(f"Total time: {total_time:.1f}s = {total_time/60:.1f}min")
    print(f"Output per scene: walkable_cells.json + difficulty_scores.json + walkable_grid.png")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
