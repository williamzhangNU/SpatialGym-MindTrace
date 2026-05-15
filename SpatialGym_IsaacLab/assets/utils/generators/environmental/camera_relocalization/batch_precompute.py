"""All-in-one scene preprocessing for camera_relocalization.

Per-scene pipeline:
  1. walkable_grid (``process_scene``) → ``walkable_cells.json``
  2. shared phase-1 (``compute_state_graph``) → ``visibility.json``,
     ``fov_cells.json``, ``pair_candidates.json``
  3. CR phase-2 (``precompute_cr_difficulty``) → ``camera_relocalization/pairs.json``
  4. ``render_walkable_png`` → ``walkable_grid.png``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Shared phase-1 + walkable_grid live one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from precompute_cr_difficulty import precompute_cr_difficulty  # noqa: E402
from precompute_state_graph import compute_state_graph  # noqa: E402
from walkable_grid import process_scene, render_walkable_png  # noqa: E402


def find_all_scenes(data_dir: Path) -> list[tuple[Path, str]]:
    """Find all scenes under data_dir, auto-detecting dataset type."""
    scenes: list[tuple[Path, str]] = []

    for p in sorted(data_dir.rglob("rooms.json")):
        scenes.append((p.parent, "interioragent"))

    for p in sorted(data_dir.rglob("StructureMesh/boundary_points.json")):
        scenes.append((p.parent.parent, "internscenes-gen"))

    for p in sorted(data_dir.rglob("room_geometry")):
        if p.is_dir() and (p.parent / "combined_house" / "house.dmd.yaml").exists():
            scenes.append((p.parent, "scenesmith"))

    seen: set[Path] = set()
    unique: list[tuple[Path, str]] = []
    for sd, dt in scenes:
        if sd not in seen:
            seen.add(sd)
            unique.append((sd, dt))
    return unique


def run_scene(args: tuple) -> tuple[str, int, float, str]:
    """Run full pipeline for one scene.

    Returns:
        ``(name, n_pairs, elapsed, status_message)``.
    """
    scene_dir, dataset_type, step, camera_height, h_fov, v_fov, \
        move_step, min_fov, force = args
    t0 = time.time()
    status_parts: list[str] = []

    wj = scene_dir / "walkable_cells.json"
    if force or not wj.exists():
        n_cells = process_scene(scene_dir, step, dataset_type)
        if n_cells <= 0:
            return scene_dir.name, 0, time.time() - t0, "SKIP (no walkable cells)"
        status_parts.append(f"grid={n_cells}")
    else:
        status_parts.append("grid=cached")

    # Shared phase-1: state graph + FOV + pair candidates.
    pc_json = scene_dir / "pair_candidates.json"
    if force or not pc_json.exists():
        n_cand = compute_state_graph(
            scene_dir,
            camera_height=camera_height,
            h_fov_deg=h_fov, v_fov_deg=v_fov, move_step=move_step,
        )
        status_parts.append(f"candidates={max(n_cand, 0):,}")
    else:
        status_parts.append("candidates=cached")

    # CR phase-2: D-score + tier per pair.
    pj = scene_dir / "camera_relocalization" / "pairs.json"
    if force or not pj.exists():
        n_pairs = precompute_cr_difficulty(scene_dir, min_fov_score=min_fov)
        n_pairs = max(n_pairs, 0)
        status_parts.append(f"pairs={n_pairs:,}")
    else:
        with open(pj) as f:
            n_pairs = json.load(f)["stats"]["n_pairs"]
        status_parts.append(f"pairs=cached({n_pairs:,})")

    png = scene_dir / "walkable_grid.png"
    if force or not png.exists():
        try:
            render_walkable_png(scene_dir)
            status_parts.append("png=ok")
        except Exception as e:
            status_parts.append(f"png=ERR({e})")
    else:
        status_parts.append("png=cached")

    elapsed = time.time() - t0
    return scene_dir.name, n_pairs, elapsed, " | ".join(status_parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="All-in-one CR scene preprocessing: walkable grid → state graph → pairs → PNG.",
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
            print(f"\n  WARNING: {n_ia} InteriorAgent scene(s) detected but pxr not available.")
            print(f"    InteriorAgent requires pxr for obstacle height extraction.")
            print(f"    Run with an env that has usd-core installed.")

    tasks = [
        (sd, dt, args.step, args.camera_height, args.h_fov, args.v_fov,
         args.move_step, args.min_fov_score, args.force)
        for sd, dt in all_scenes
    ]

    print(f"\nProcessing with {args.scene_workers} workers...\n")
    t0 = time.time()
    total_pairs = 0
    results: list[tuple[str, int, float, str]] = []
    failed: list[tuple[str, str]] = []

    if args.scene_workers <= 1:
        for task in tasks:
            scene_name = task[0].name
            try:
                name, n, elapsed, status = run_scene(task)
            except Exception as e:
                print(f"  [ERROR] {scene_name}: {type(e).__name__}: {e}")
                failed.append((scene_name, f"{type(e).__name__}: {e}"))
                continue
            results.append((name, n, elapsed, status))
            total_pairs += n
            print(f"  {name}: {status} ({elapsed:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=args.scene_workers) as executor:
            futures = {executor.submit(run_scene, t): t[0].name for t in tasks}
            for future in as_completed(futures):
                scene_name = futures[future]
                try:
                    name, n, elapsed, status = future.result()
                except Exception as e:
                    print(f"  [ERROR] {scene_name}: {type(e).__name__}: {e}")
                    failed.append((scene_name, f"{type(e).__name__}: {e}"))
                    continue
                results.append((name, n, elapsed, status))
                total_pairs += n
                print(f"  {name}: {status} ({elapsed:.1f}s)")

    total_time = time.time() - t0
    print(f"\nDONE: {len(results)} scenes, {total_pairs:,} total pairs "
          f"({total_time:.1f}s = {total_time/60:.1f}min)")
    if failed:
        print(f"\nFAILED ({len(failed)}):")
        for name, msg in failed:
            print(f"  {name}: {msg}")


if __name__ == "__main__":
    main()
