#!/usr/bin/env python3
"""
Batch pipeline for InternScenes-Gen:

For each room type, select up to N scenes, then for each scene:
1) Convert GLB layout to USD using compose_genscene.py (with --no-ceiling)
2) Render RGB images in Isaac Sim using render_internscenes_gen_images.py
   (camera poses are computed from the USD stage bbox inside the render script)

No separate camera-pose step is needed: render_internscenes_gen_images.py opens the USD,
computes world bbox, derives top + one corner + one egocentric view, and writes camera_poses.json.

Assumes:
- The "internscenes" conda environment is available for compose_genscene.py
- Isaac Sim at /home/user/isaacsim with python.sh for the render script
- Layout_info and Asset_Library for InternScenes-Gen are available

Typical usage:

    cd /home/user/jingwen/SpatialGym/Navigation/filter_test

    python batch_render_internscenes_gen.py \
        --layout-info-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info \
        --asset-library-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Asset_Library \
        --converted-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted \
        --glb2usd-script /home/user/jingwen/SpatialGym/Navigation/data_converter/scene_format_convert/glb2usd.py \
        --room-types bathroom bedroom diningroom kitchen livingroom \
        --scenes-per-type 10 \
        --skip-existing-usd \
        --skip-existing-renders
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, List


NAV_ROOT = Path("/home/user/jingwen/SpatialGym/Navigation").resolve()
DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen").resolve()
EVER_DOWNLOADED_JSON = NAV_ROOT / "filter_test/scene_lists/internscenes/internscenes_ever_downloaded.json"

COMPOSE_SCRIPT = NAV_ROOT / "data_converter/datasets/internscenes/compose_genscene.py"
RENDER_IMAGES_SCRIPT = NAV_ROOT / "filter_test/internscenes/render_internscenes_gen_images.py"
ISAAC_PYTHON = Path("/home/user/isaacsim/python.sh")


def load_ever_downloaded_ids() -> set[str]:
    """Scene ids we have ever had in Converted; never re-download these."""
    if not EVER_DOWNLOADED_JSON.exists():
        return set()
    data = json.loads(EVER_DOWNLOADED_JSON.read_text(encoding="utf-8"))
    return set(data.get("scene_ids_ever_downloaded", []))


def _append_to_ever_downloaded(new_scene_ids: List[str]) -> None:
    """Append newly added scene_ids to ever_downloaded.json so next add won't re-download them."""
    EVER_DOWNLOADED_JSON.parent.mkdir(parents=True, exist_ok=True)
    if EVER_DOWNLOADED_JSON.exists():
        data = json.loads(EVER_DOWNLOADED_JSON.read_text(encoding="utf-8"))
    else:
        data = {
            "description": "All scene_ids ever in Converted. Use to avoid re-downloading.",
            "keep_avg_threshold": 8.5,
            "total": 0,
            "kept_count": 0,
            "egocentric_out_count": 0,
            "with_vlm_count": 0,
            "scene_ids_ever_downloaded": [],
            "entries": [],
        }
    existing_ids = set(data.get("scene_ids_ever_downloaded", []))
    to_append = [sid for sid in new_scene_ids if sid not in existing_ids]
    if not to_append:
        return
    for sid in to_append:
        room_type, scene_index = sid.split("/", 1)
        data["entries"].append({
            "scene_id": sid,
            "room_type": room_type,
            "scene_index": scene_index,
            "egocentric_out": True,
            "plausibility_pass": None,
            "color_pass": None,
            "avg_score_higher": None,
            "kept": False,
            "reason": "newly_added",
        })
    data["scene_ids_ever_downloaded"] = sorted(set(data["scene_ids_ever_downloaded"]) | set(to_append))
    data["total"] = len(data["scene_ids_ever_downloaded"])
    EVER_DOWNLOADED_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[batch] Appended {len(to_append)} scene ids to {EVER_DOWNLOADED_JSON.name}")


def run(cmd: List[str]) -> None:
    """Run a command, raising on non-zero exit."""
    print(f"[batch] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}: {' '.join(cmd)}")


def iter_room_types(layout_info_root: Path) -> Iterable[str]:
    """Yield room type names (subdirectories under Layout_info)."""
    for entry in sorted(layout_info_root.iterdir()):
        if entry.is_dir():
            yield entry.name


def iter_scene_ids_for_room(layout_info_root: Path, room_type: str, max_scenes: int) -> List[str]:
    """Return up to max_scenes scene ids for a given room type."""
    room_dir = layout_info_root / room_type
    if not room_dir.is_dir():
        return []

    scene_ids: List[str] = []
    for entry in sorted(room_dir.iterdir()):
        if entry.is_dir():
            scene_ids.append(f"{room_type}/{entry.name}")
        if len(scene_ids) >= max_scenes:
            break
    return scene_ids


def iter_scene_ids_to_add(
    layout_info_root: Path,
    converted_root: Path,
    room_type: str,
    add_count: int,
    ever_downloaded_ids: set[str],
) -> List[str]:
    """
    Return up to add_count NEW scene ids from Layout_info that are not in Converted
    and not in ever_downloaded (so we never re-download the 260+250+260 or any screened-out).
    """
    layout_room = layout_info_root / room_type
    converted_room = converted_root / room_type
    if not layout_room.is_dir():
        return []

    existing = set()
    if converted_room.is_dir():
        for d in converted_room.iterdir():
            if d.is_dir():
                existing.add(d.name)

    scene_ids: List[str] = []
    for entry in sorted(layout_room.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name in existing:
            continue
        sid = f"{room_type}/{entry.name}"
        if sid in ever_downloaded_ids:
            continue
        scene_ids.append(sid)
        if len(scene_ids) >= add_count:
            break
    return scene_ids


def iter_scene_ids_from_converted(converted_root: Path) -> List[str]:
    """Discover all scene ids that already have composed_scene.usd under Converted."""
    scene_ids: List[str] = []
    for room_dir in sorted(converted_root.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        for scene_dir in sorted(room_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            usd_path = scene_dir / "composed_scene.usd"
            if usd_path.exists():
                scene_ids.append(f"{room_type}/{scene_dir.name}")
    return scene_ids


def process_scene(
    scene_id: str,
    layout_info_root: Path,
    asset_library_root: Path,
    converted_root: Path,
    glb2usd_script: Path,
    skip_existing_usd: bool,
    skip_existing_renders: bool,
) -> None:
    """Run compose + camera poses + image rendering for one scene."""
    room_type, scene_index = scene_id.split("/", 1)
    scene_dir = converted_root / room_type / scene_index
    usd_path = scene_dir / "composed_scene.usd"
    renders_dir = scene_dir / "renders"

    # Step 1: compose USD (if needed)
    if usd_path.exists() and skip_existing_usd:
        print(f"[batch] USD already exists, skipping compose: {usd_path}")
    else:
        print(f"[batch] Composing USD for scene {scene_id}")
        cmd = [
            sys.executable,
            str(COMPOSE_SCRIPT),
            "--scene-name",
            scene_id,
            "--layout-info-root",
            str(layout_info_root),
            "--asset-library-root",
            str(asset_library_root),
            "--glb2usd-script",
            str(glb2usd_script),
            "--no-ceiling",
        ]
        run(cmd)

    # Step 2: render images in Isaac Sim (poses are computed from USD bbox inside the script)
    renders_dir.mkdir(parents=True, exist_ok=True)
    top_png = renders_dir / "top.png"
    corner_ne_png = renders_dir / "corner_ne.png"
    egocentric_png = renders_dir / "egocentric.png"
    if skip_existing_renders and top_png.exists() and corner_ne_png.exists() and egocentric_png.exists():
        print(f"[batch] Render images already exist for {scene_id}, skipping Isaac render.")
    else:
        print(f"[batch] Rendering images in Isaac Sim for scene {scene_id}")
        cmd_render = [
            str(ISAAC_PYTHON),
            str(RENDER_IMAGES_SCRIPT),
            "--scene-id",
            scene_id,
            "--converted-root",
            str(converted_root),
            "--headless",
        ]
        run(cmd_render)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch convert + render InternScenes-Gen scenes for multiple room types."
    )
    parser.add_argument(
        "--layout-info-root",
        type=str,
        default=str(DATA_ROOT / "Layout_info"),
        help="Root directory for InternScenes-Gen Layout_info.",
    )
    parser.add_argument(
        "--asset-library-root",
        type=str,
        default=str(DATA_ROOT / "Asset_Library"),
        help="Root directory for InternScenes-Gen Asset_Library.",
    )
    parser.add_argument(
        "--converted-root",
        type=str,
        default=str(DATA_ROOT / "Converted"),
        help="Output root for composed USD scenes and renders.",
    )
    parser.add_argument(
        "--glb2usd-script",
        type=str,
        default=str(NAV_ROOT / "data_converter/scene_format_convert/glb2usd.py"),
        help="Path to glb2usd conversion script.",
    )
    parser.add_argument(
        "--room-types",
        type=str,
        nargs="*",
        default=[],
        help="Room types to process. If empty, all subdirectories under Layout_info are used.",
    )
    parser.add_argument(
        "--scenes-per-type",
        type=int,
        default=10,
        help="Maximum number of scenes to process per room type.",
    )
    parser.add_argument(
        "--skip-existing-usd",
        action="store_true",
        help="If set, skip compose step when composed_scene.usd already exists.",
    )
    parser.add_argument(
        "--skip-existing-renders",
        action="store_true",
        help="If set, skip Isaac render when all three PNGs already exist.",
    )
    parser.add_argument(
        "--only-render-existing",
        action="store_true",
        help=(
            "Discover scenes from Converted dir only: render every scene that already has composed_scene.usd. "
            "Optional: use --room-types to limit to specific room types (e.g. one terminal livingroom, one diningroom)."
        ),
    )
    parser.add_argument(
        "--add-scenes-per-type",
        type=int,
        default=0,
        help=(
            "Add N NEW scenes per room type from Layout_info (excluding those already in Converted). "
            "Compose (no-ceiling) + render for each. Use with --room-types."
        ),
    )

    args = parser.parse_args()

    layout_info_root = Path(args.layout_info_root).resolve()
    asset_library_root = Path(args.asset_library_root).resolve()
    converted_root = Path(args.converted_root).resolve()
    glb2usd_script = Path(args.glb2usd_script).resolve()

    if args.only_render_existing:
        scene_ids = iter_scene_ids_from_converted(converted_root)
        if args.room_types:
            allowed = set(args.room_types)
            scene_ids = [sid for sid in scene_ids if sid.split("/", 1)[0] in allowed]
            print(f"[batch] Only render existing (room_types={args.room_types}): {len(scene_ids)} scenes")
        else:
            print(f"[batch] Only render existing: found {len(scene_ids)} scenes with composed_scene.usd in {converted_root}")
        if not scene_ids:
            print("[batch] Nothing to do.")
            return
        for scene_id in scene_ids:
            try:
                process_scene(
                    scene_id=scene_id,
                    layout_info_root=layout_info_root,
                    asset_library_root=asset_library_root,
                    converted_root=converted_root,
                    glb2usd_script=glb2usd_script,
                    skip_existing_usd=True,
                    skip_existing_renders=args.skip_existing_renders,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[batch] ERROR processing {scene_id}: {exc}")
        return

    if args.add_scenes_per_type > 0:
        room_types = args.room_types or ["bedroom", "diningroom", "livingroom"]
        if not args.room_types:
            print("[batch] --add-scenes-per-type: using room-types bedroom diningroom livingroom")
        ever_downloaded_ids = load_ever_downloaded_ids()
        if ever_downloaded_ids:
            print(f"[batch] Excluding {len(ever_downloaded_ids)} ever-downloaded scene ids (internscenes_ever_downloaded.json)")
        all_added: List[str] = []
        for room_type in room_types:
            scene_ids = iter_scene_ids_to_add(
                layout_info_root, converted_root, room_type, args.add_scenes_per_type, ever_downloaded_ids
            )
            if not scene_ids:
                print(f"[batch] No new scenes to add for '{room_type}'")
                continue
            print(f"[batch] Adding {len(scene_ids)} new scenes for {room_type}: {scene_ids[:5]}...")
            for scene_id in scene_ids:
                try:
                    process_scene(
                        scene_id=scene_id,
                        layout_info_root=layout_info_root,
                        asset_library_root=asset_library_root,
                        converted_root=converted_root,
                        glb2usd_script=glb2usd_script,
                        skip_existing_usd=False,
                        skip_existing_renders=False,
                    )
                    all_added.append(scene_id)
                except Exception as exc:  # noqa: BLE001
                    print(f"[batch] ERROR processing {scene_id}: {exc}")
        if all_added:
            manifest_dir = Path(__file__).resolve().parent.parent / "visualization" / "egocentric_contact_sheets"
            manifest_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            manifest_path = manifest_dir / f"added_scenes_{stamp}.json"
            manifest_path.write_text(
                json.dumps({"added_scene_ids": all_added, "add_count_per_type": args.add_scenes_per_type}, indent=2),
                encoding="utf-8",
            )
            print(f"[batch] Wrote added-scenes manifest: {manifest_path}")
            # Append new scene_ids to ever_downloaded so next add batch won't re-download these
            _append_to_ever_downloaded(all_added)
        return

    if args.room_types:
        room_types = args.room_types
    else:
        room_types = list(iter_room_types(layout_info_root))

    print(f"[batch] Layout_info root: {layout_info_root}")
    print(f"[batch] Asset_Library root: {asset_library_root}")
    print(f"[batch] Converted root: {converted_root}")
    print(f"[batch] Room types: {room_types}")
    print(f"[batch] Scenes per type: {args.scenes_per_type}")

    for room_type in room_types:
        scene_ids = iter_scene_ids_for_room(layout_info_root, room_type, args.scenes_per_type)
        if not scene_ids:
            print(f"[batch] No scenes found for room type '{room_type}', skipping.")
            continue

        print(f"[batch] Processing room type '{room_type}' with scenes: {scene_ids}")
        for scene_id in scene_ids:
            try:
                process_scene(
                    scene_id=scene_id,
                    layout_info_root=layout_info_root,
                    asset_library_root=asset_library_root,
                    converted_root=converted_root,
                    glb2usd_script=glb2usd_script,
                    skip_existing_usd=args.skip_existing_usd,
                    skip_existing_renders=args.skip_existing_renders,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[batch] ERROR processing {scene_id}: {exc}")


if __name__ == "__main__":
    main()

