#!/usr/bin/env python3
"""
Render SceneSmith manipuland thumbnails for PPT usage.

Compared to interioragent/internscenes:
- We use SceneSmith DMD parsing (same logic as list_manipulands_from_dmd.py) to
  select manipulands (movable objects) from house/room scenes.
- For each selected instance, we render a single object as an isolated USD
  reference (we reference the instance's local .gltf with `file://...`).
- We stitch per-bucket montages with the same style/parameters as interioragent.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import carb.settings
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description="Render SceneSmith sampleable objects montage.")
parser.add_argument(
    "--data-root",
    type=str,
    default="/home/user/jingwen/Data/test_subset/scenesmith",
    help="SceneSmith root containing house/ and room/ folders.",
)
parser.add_argument(
    "--welded",
    action="store_true",
    help="Use house_furniture_welded.dmd.yaml instead of house.dmd.yaml.",
)
parser.add_argument(
    "--bucket-mode",
    type=str,
    default="all",
    choices=["all", "static", "movable_small", "movable_large"],
    help="Which bucket(s) to render.",
)
parser.add_argument(
    "--background-env-url",
    type=str,
    default="/Isaac/Environments/Grid/default_environment.usd",
    help="Background environment USD url under Isaac Sim assets root.",
)
parser.add_argument(
    "--target-max-extent",
    type=float,
    default=1.6,
    help="After scaling-equivalent, aim max bbox dimension <= this value (meters).",
)
parser.add_argument(
    "--camera-distance-multiplier",
    type=float,
    default=0.5,
    help="Multiply planned camera distance to make object appear larger.",
)
parser.add_argument(
    "--base-height",
    type=float,
    default=0.2,
    help="Place object around this Z height (meters) before rendering.",
)
parser.add_argument(
    "--render-width",
    type=int,
    default=512,
    help="RGB render width in pixels.",
)
parser.add_argument(
    "--render-height",
    type=int,
    default=512,
    help="RGB render height in pixels.",
)
parser.add_argument(
    "--grid-cols",
    type=int,
    default=5,
    help="Montage grid columns.",
)
parser.add_argument(
    "--grid-rows",
    type=int,
    default=5,
    help="Montage grid rows.",
)
parser.add_argument(
    "--max-scenes",
    type=int,
    default=50,
    help="Cap number of scenes scanned under data-root (for debug/perf).",
)
parser.add_argument(
    "--interioragent-rules",
    type=str,
    default=str(Path(__file__).resolve().parents[1] / "interioragent" / "category_sampling_rules.json"),
    help="Reuse interioragent bucket mapping by normalizing SceneSmith asset names.",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run Isaac Sim in headless mode.",
)

args, _unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": bool(args.headless)})

import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleXFormPrim  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage, open_stage  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402


# ----------------------------
# Scenesmith selection helpers
# ----------------------------

SCENESMITH_THIS_DIR = Path(__file__).resolve().parent
if str(SCENESMITH_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(SCENESMITH_THIS_DIR))


def _ensure_yaml_available() -> None:
    """
    list_manipulands_from_dmd.py depends on PyYAML.
    Isaac Sim Python env may not ship it by default.
    """

    try:
        import yaml  # noqa: F401

        return
    except Exception:
        # Minimal lazy install.
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyyaml"])


_OBJ_PRIM_CHILD_RE = re.compile(r"^_(\d+)_([A-Za-z0-9]+)_")  # kept for parity; unused here


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _iter_scenes(data_root: Path) -> Iterable[tuple[str, Path]]:
    count = 0
    for subset in ("house", "room"):
        sub_dir = data_root / subset
        if not sub_dir.is_dir():
            continue
        for scene_dir in sorted(sub_dir.glob("scene_*")):
            if not scene_dir.is_dir():
                continue
            scene_id = f"{scene_dir.name}"
            yield scene_id, scene_dir
            count += 1
            if count >= args.max_scenes:
                return


def _semantic_asset_name_from_folder(folder: str) -> str:
    # Mirrors list_manipulands_from_dmd.py: strip trailing _<digits>.
    return re.sub(r"_\d{6,}$", "", folder) or folder


def _semantic_from_sdf_path(sdf_resolved_path: str) -> str:
    p = str(sdf_resolved_path).replace("\\", "/")
    m = re.search(r"manipuland/sdf/([^/]+)/", p, re.IGNORECASE)
    folder = m.group(1) if m else ""
    return _semantic_asset_name_from_folder(folder)


def _normalize_semantic_to_category(semantic: str, category_buckets: dict[str, str]) -> str:
    """
    Normalize SceneSmith semantic asset names into interioragent-style category_type.

    Example:
    - paperback_book / hardcover_book / compact_paperback_book -> book
    - throw_blanket -> blanket
    - bud_vase -> vase
    """

    s = str(semantic).strip().lower()
    if not s:
        return "unknown"

    if s in category_buckets:
        return s

    # Strong keyword rules for our SceneSmith test assets.
    if "book" in s or "magazine" in s:
        return "book"
    if "blanket" in s:
        return "blanket"
    if "pillow" in s:
        return "pillow"
    if "vase" in s:
        return "vase"
    if "tray" in s:
        return "tray"
    if "mug" in s or "cup" in s:
        return "cup"
    if "plant" in s:
        return "flower"
    if "pen" in s or "notebook" in s or "envelope" in s:
        return "office_supply"
    if "photo" in s:
        return "picture_frame"
    if "remote" in s or s.startswith("tv_"):
        return "television"
    if "computer" in s or "laptop" in s:
        return "computer"

    # Objects outside the interioragent taxonomy default to "unknown" (static).
    return "unknown"


def _list_manipulands_for_scene(scene_dir: Path, welded: bool) -> list[dict[str, Any]]:
    """
    Reuse selection logic from list_manipulands_from_dmd.py.
    We parse DMD and collect instances under generated_assets/manipuland.
    """

    _ensure_yaml_available()
    from list_manipulands_from_dmd import collect_manipulands, discover_scenes_under_scenesmith  # type: ignore

    dmd_name = "house_furniture_welded.dmd.yaml" if welded else "house.dmd.yaml"
    dmd_path = (scene_dir / "combined_house" / dmd_name).resolve()
    if not dmd_path.is_file():
        # Some layouts might have the dmd under combined_house but not for all subsets.
        raise FileNotFoundError(f"Missing DMD: {dmd_path}")

    report = collect_manipulands(dmd_path=dmd_path, scene_dir=scene_dir, state_registry=None)
    return list(report.get("instances") or [])


@dataclass(frozen=True)
class CandidateObject:
    scene_id: str
    obj_uid: int
    category_type: str
    bucket: str
    sdf_resolved_path: str
    semantic_asset_name: str


def _compute_bbox(stage: Any, prim: Usd.Prim) -> tuple[list[float], list[float], list[float]]:
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    world_bbox = bbox_cache.ComputeWorldBound(prim)
    r = world_bbox.ComputeAlignedRange()
    bounds_min = [float(r.GetMin()[0]), float(r.GetMin()[1]), float(r.GetMin()[2])]
    bounds_max = [float(r.GetMax()[0]), float(r.GetMax()[1]), float(r.GetMax()[2])]
    center = [
        float((bounds_min[0] + bounds_max[0]) * 0.5),
        float((bounds_min[1] + bounds_max[1]) * 0.5),
        float((bounds_min[2] + bounds_max[2]) * 0.5),
    ]
    return bounds_min, bounds_max, center


def _max_extent_from_bounds(bounds_min: list[float], bounds_max: list[float]) -> float:
    size = [
        float(bounds_max[0] - bounds_min[0]),
        float(bounds_max[1] - bounds_min[1]),
        float(bounds_max[2] - bounds_min[2]),
    ]
    return float(max(abs(size[0]), abs(size[1]), abs(size[2])))


def ensure_lights() -> None:
    """Ensure stable lighting for thumbnails (aligned with interioragent)."""

    stage = get_current_stage()

    dome_path = Sdf.Path("/World/ObjSampler_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(1.5)
    dome.CreateExposureAttr(9.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)

    dist_path = Sdf.Path("/World/ObjSampler_DistantLight")
    dist = UsdLux.DistantLight.Define(stage, dist_path)
    dist.CreateIntensityAttr(2.0)
    dist.CreateExposureAttr(10.0)
    dist.CreateAngleAttr(0.53)
    dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    rotate_xyz = (25.0, 0.0, 160.0)  # degrees
    dist_prim = stage.GetPrimAtPath(dist_path)
    if dist_prim:
        xform = UsdGeom.Xformable(dist_prim)
        if not dist_prim.HasAttribute("xformOp:rotateXYZ"):
            xform.AddRotateXYZOp()
        dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*rotate_xyz))


def stitch_montage(
    tile_paths: list[Path],
    labels: list[str],
    grid_cols: int,
    grid_rows: int,
    tile_w: int,
    tile_h: int,
    out_path: Path,
) -> None:
    canvas = Image.new("RGB", (grid_cols * tile_w, grid_rows * tile_h), color=(30, 30, 30))

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=30)
    except Exception:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)

    box_h = 52
    for idx, (p, label) in enumerate(zip(tile_paths, labels)):
        if idx >= grid_cols * grid_rows:
            break
        r = idx // grid_cols
        c = idx % grid_cols
        x0 = c * tile_w
        y0 = r * tile_h

        tile = Image.open(p).convert("RGB")
        tile = tile.resize((tile_w, tile_h))
        canvas.paste(tile, (x0, y0))

        txt = str(label).strip()[:32]
        y_box0 = y0 + tile_h - box_h
        draw.rectangle([x0, y_box0, x0 + tile_w, y0 + tile_h], fill=(0, 0, 0))

        try:
            tb = draw.textbbox((0, 0), txt, font=font)
            text_w = tb[2] - tb[0]
            text_h = tb[3] - tb[1]
        except Exception:
            text_w, text_h = tile_w // 2, 18
        x_text = x0 + (tile_w - text_w) // 2
        y_text = y_box0 + (box_h - text_h) // 2
        draw.text((x_text, y_text), txt, fill=(255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def select_candidates() -> tuple[dict[str, list[CandidateObject]], dict[str, Any]]:
    """
    SceneSmith manipulands do not have an explicit small/large taxonomy in our
    current test_subset outputs. Also, many scenes do not have house_state.json,
    so object_type is not available.

    To guarantee "text matches the rendered object", we use the manipuland
    semantic asset name (strip trailing _<digits>) as BOTH:
      - the label shown in montage
      - the category_type used for file naming
    """

    data_root = Path(args.data_root).expanduser().resolve()

    buckets_all = ["sampleable"]
    buckets_to_use = ["sampleable"]  # always one montage for scenesmith

    capacity = int(args.grid_rows * args.grid_cols)
    max_candidates = max(capacity * 5, capacity)

    per_bucket_cat: dict[str, dict[str, list[CandidateObject]]] = {b: {} for b in buckets_to_use}

    # Select from scenesmith DMD instances.
    for scene_index, scene_dir in enumerate(sorted(data_root.glob("*/scene_*"))):
        # data_root contains house/ and room/ dirs; we need the ones with combined_house.
        if not (scene_dir / "combined_house").is_dir():
            continue
        if scene_index >= args.max_scenes:
            break

        scene_id = scene_dir.name
        instances = _list_manipulands_for_scene(scene_dir=scene_dir, welded=bool(args.welded))
        for obj_uid, inst in enumerate(instances):
            sdf_resolved_path = inst.get("sdf_resolved_path")
            if not sdf_resolved_path:
                continue
            semantic = _semantic_from_sdf_path(str(sdf_resolved_path))
            # label == semantic, so it always matches the underlying asset.
            category_type = semantic
            bucket = "sampleable"
            per_bucket_cat[bucket].setdefault(category_type, []).append(
                CandidateObject(
                    scene_id=scene_id,
                    obj_uid=obj_uid,
                    category_type=category_type,
                    bucket=bucket,
                    sdf_resolved_path=str(sdf_resolved_path),
                    semantic_asset_name=semantic,
                )
            )

    # Interleave across semantic asset names for diversity.
    per_bucket_ordered: dict[str, list[CandidateObject]] = {b: [] for b in buckets_to_use}
    for bucket in buckets_to_use:
        cat_map = per_bucket_cat[bucket]
        if not cat_map:
            continue
        cats_sorted = sorted(cat_map.keys(), key=lambda c: (-len(cat_map[c]), c))
        max_len = max((len(cat_map[c]) for c in cats_sorted), default=0)

        ordered: list[CandidateObject] = []
        for cat in cats_sorted:
            if len(ordered) >= max_candidates:
                break
            lst = cat_map.get(cat, [])
            if not lst:
                continue
            ordered.append(lst[0])

        if len(ordered) < max_candidates:
            for i in range(1, max_len):
                for cat in cats_sorted:
                    if len(ordered) >= max_candidates:
                        break
                    lst = cat_map.get(cat, [])
                    if i < len(lst):
                        ordered.append(lst[i])

        per_bucket_ordered[bucket] = ordered[:max_candidates]

    debug = {
        "capacity": capacity,
        "bucket_counts": {b: len(per_bucket_ordered.get(b, [])) for b in buckets_all},
        "max_candidates": max_candidates,
        "welded": bool(args.welded),
        "label_mode": "semantic_asset_name",
    }
    return per_bucket_ordered, debug


def render_one_object(stage: Any, world: World, cand: CandidateObject, out_tile: Path) -> None:
    # Use a fixed prim path for easier scene cleanup.
    prim_path = "/World/ObjSampler/obj"
    if stage.GetPrimAtPath(prim_path).IsValid():
        stage.RemovePrim(prim_path)
    xform_parent = "/World/ObjSampler"
    if stage.GetPrimAtPath(xform_parent).IsValid():
        # Keep /World/ObjSampler as container; but removing child prim is enough.
        pass

    sdf_path = Path(cand.sdf_resolved_path)
    gltf_path = sdf_path.with_suffix(".gltf")
    if not gltf_path.is_file():
        raise FileNotFoundError(f"Missing gltf for {sdf_path}: {gltf_path}")

    gltf_uri = f"file://{str(gltf_path)}"
    add_reference_to_stage(usd_path=gltf_uri, prim_path=prim_path)

    # Compute bbox scale.
    bbox_min, bbox_max, _center = _compute_bbox(stage, stage.GetPrimAtPath(prim_path))
    max_extent = _max_extent_from_bounds(bbox_min, bbox_max)
    if max_extent <= 0:
        uniform_scale = 1.0
    else:
        uniform_scale = float(args.target_max_extent) / float(max_extent)

    base_pos = np.array([0.0, 0.0, float(args.base_height)], dtype=np.float64)
    SingleXFormPrim(
        prim_path=prim_path,
        name=f"obj_{cand.category_type}",
        position=base_pos,
        reset_xform_properties=True,
        scale=np.array([uniform_scale, uniform_scale, uniform_scale], dtype=np.float64),
    )

    # Compute bbox again for camera.
    bbox_min2, bbox_max2, center2 = _compute_bbox(stage, stage.GetPrimAtPath(prim_path))
    max_extent2 = _max_extent_from_bounds(bbox_min2, bbox_max2)

    if max_extent2 < 0.3:
        prefer_distance = 1.5 + max_extent2 * 1.5
    elif max_extent2 < 1.0:
        prefer_distance = 2.0 + max_extent2 * 1.5
    else:
        prefer_distance = 3.5 + max_extent2 * 0.5

    d = float(prefer_distance) * float(args.camera_distance_multiplier)
    center_np = np.array(center2, dtype=np.float64)
    cam_pos = (center_np + np.array([d, d, d * 0.8], dtype=np.float64)).tolist()

    out_tile.parent.mkdir(parents=True, exist_ok=True)

    with rep.new_layer():
        cam = rep.create.camera(position=cam_pos, look_at=center2)
        render_product = rep.create.render_product(cam, resolution=(args.render_width, args.render_height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_annot.attach(render_product)

        for _ in range(10):
            simulation_app.update()

        rep.orchestrator.step(rt_subframes=4)
        rgb_data = rgb_annot.get_data()
        rgb_annot.detach()

    if isinstance(rgb_data, np.ndarray):
        img_array = rgb_data
    else:
        img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)

    if img_array.dtype != np.uint8:
        max_val = float(img_array.max()) if img_array.size > 0 else 1.0
        if max_val <= 1.0:
            img_array = (img_array * 255.0).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)

    Image.fromarray(img_array).save(out_tile)


def main() -> int:
    output_root = Path(__file__).resolve().parent / "outputs/objects"
    output_root.mkdir(parents=True, exist_ok=True)

    candidates_by_bucket, meta = select_candidates()
    capacity = int(args.grid_rows * args.grid_cols)

    # Save selection summary.
    try:
        (output_root / "candidates_summary.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass

    # World + stage.
    world = World(stage_units_in_meters=1.0)
    world.reset()
    stage = get_current_stage()

    # Load background env.
    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        raise RuntimeError("Could not get Isaac Sim assets root path")
    bg_usd_path = assets_root_path + str(args.background_env_url)
    if not open_stage(bg_usd_path):
        raise RuntimeError(f"Failed to open background env: {bg_usd_path}")
    stage = get_current_stage()

    ensure_lights()
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    rep.orchestrator.preview()

    # SceneSmith: one montage only.
    buckets_to_render = ["sampleable"]
    for b in buckets_to_render:
        candidates = list(candidates_by_bucket.get(b, []))
        if not candidates:
            print(f"[scenesmith] bucket={b} has no objects, skip.", flush=True)
            continue

        bucket_dir = output_root / b
        tile_dir = bucket_dir / "tiles"
        tile_dir.mkdir(parents=True, exist_ok=True)

        tile_paths: list[Path] = []
        labels: list[str] = []

        # Render until we fill the grid capacity.
        for cand in candidates:
            if len(tile_paths) >= capacity:
                break
            out_tile = tile_dir / f"{len(tile_paths):02d}_{cand.category_type}.png"
            try:
                print(
                    f"[scenesmith] render bucket={b} tile={len(tile_paths)+1}/{len(candidates)} "
                    f"scene={cand.scene_id} cat={cand.category_type} semantic={cand.semantic_asset_name}",
                    flush=True,
                )
                render_one_object(stage, world, cand, out_tile)
                tile_paths.append(out_tile)
                labels.append(cand.category_type)
            except Exception as e:
                print(
                    f"[scenesmith] WARN failed render scene={cand.scene_id} cat={cand.category_type} "
                    f"semantic={cand.semantic_asset_name}: {type(e).__name__}: {e}",
                    flush=True,
                )
                continue

        out_montage = bucket_dir / f"montage_{b}_{args.grid_rows}x{args.grid_cols}.png"
        stitch_montage(
            tile_paths=tile_paths,
            labels=labels,
            grid_cols=int(args.grid_cols),
            grid_rows=int(args.grid_rows),
            tile_w=int(args.render_width),
            tile_h=int(args.render_height),
            out_path=out_montage,
        )
        print(f"[scenesmith] saved montage: {out_montage}", flush=True)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()

