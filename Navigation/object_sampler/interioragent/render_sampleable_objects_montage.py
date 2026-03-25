#!/usr/bin/env python3
"""
Render sampleable object thumbnails (static / movable_small / movable_large)
for InteriorAgent dataset and stitch them into a montage for PPT usage.

Key idea:
- InteriorAgent test_subset provides per-object mesh USD files under
  `kujiale_XXXX/Meshes/<type>_<digits>.usd`.
- We classify `<type>` using `category_sampling_rules.json` buckets.
- For each selected category (type), we load ONE representative mesh,
  auto-uniform-scale it to a target max extent using bbox, and render from
  a camera that looks at the object's bbox center.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import carb.settings
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from isaacsim import SimulationApp


parser = argparse.ArgumentParser(description="Render InteriorAgent sampleable objects montage.")
parser.add_argument(
    "--data-root",
    type=str,
    default="/home/user/jingwen/Data/test_subset/interioragent",
    help="InteriorAgent root containing kujiale_XXXX folders.",
)
parser.add_argument(
    "--rules",
    type=str,
    default=str(Path(__file__).resolve().parent / "category_sampling_rules.json"),
    help="Category bucketing rules JSON.",
)
parser.add_argument(
    "--bucket-mode",
    type=str,
    default="all",
    choices=["all", "static", "movable_small", "movable_large"],
    help="Which bucket(s) to include in the montage.",
)
parser.add_argument(
    "--base-height",
    type=float,
    default=0.2,
    help="Place object around this Z base height (meters) before rendering.",
)
parser.add_argument(
    "--target-max-extent",
    type=float,
    default=1.6,
    help="After scaling, make max bbox dimension <= this value (meters).",
)
parser.add_argument(
    "--render-width",
    type=int,
    default=512,
    help="RGB render width (px).",
)
parser.add_argument(
    "--render-height",
    type=int,
    default=512,
    help="RGB render height (px).",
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
    "--max-categories-per-bucket",
    type=int,
    default=25,
    help="Cap number of category types per bucket (before grid filling).",
)
parser.add_argument(
    "--output-dir",
    type=str,
    default=str(Path(__file__).resolve().parent / "outputs/objects"),
    help="Output directory (PNGs + montages + candidates summary).",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run Isaac Sim in headless mode.",
)
parser.add_argument(
    "--background-env-url",
    type=str,
    default="/Isaac/Environments/Grid/default_environment.usd",
    help="Background environment USD url under Isaac Sim assets root.",
)
parser.add_argument(
    "--camera-distance-multiplier",
    type=float,
    default=0.5,
    help="Multiply planned camera distance to make object appear larger.",
)
args, unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": bool(args.headless)})

import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleXFormPrim  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.stage import open_stage  # noqa: E402
from omni.isaac.core.utils.stage import get_current_stage  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402


_TYPE_SUFFIX_RE = re.compile(r"^(.+)_(\d+)$")


@dataclass(frozen=True)
class CandidateObject:
    category_type: str
    bucket: str
    mesh_usd_path: str


def _parse_mesh_usd_to_type(mesh_usd_path: Path) -> str | None:
    name = mesh_usd_path.stem
    m = _TYPE_SUFFIX_RE.match(name)
    if not m:
        return None
    return m.group(1).strip().lower()


def _make_label(category: str, bucket: str) -> str:
    # Tile label: only show category_type (no bucket, no digits).
    return category


def _load_rules(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _compute_bbox(stage, prim_path: str) -> tuple[list[float], list[float], list[float]]:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Prim not found or invalid: {prim_path}")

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
    """Ensure simple, stable lighting for thumbnail rendering."""
    stage = get_current_stage()

    dome_path = Sdf.Path("/World/ObjSampler_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    # Slightly weaker lighting for clearer thumbnails.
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

    # Pitch, 0, yaw (degrees) for diagonal shadows similar to other renderers.
    rotate_xyz = (25.0, 0.0, 160.0)
    dist_prim = stage.GetPrimAtPath(dist_path)
    if dist_prim:
        xform = UsdGeom.Xformable(dist_prim)
        if not dist_prim.HasAttribute("xformOp:rotateXYZ"):
            xform.AddRotateXYZOp()
        dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*rotate_xyz))


def select_candidates() -> tuple[dict[str, list[CandidateObject]], dict[str, Any]]:
    data_root = Path(args.data_root).expanduser().resolve()
    rules_path = Path(args.rules).expanduser().resolve()
    rules = _load_rules(rules_path)

    category_buckets: dict[str, str] = rules.get("category_buckets") or {}
    # Fallback: if category_buckets missing, build from taxonomy lists.
    if not category_buckets:
        tax = rules.get("taxonomy") or {}
        for t in tax.get("static_explicit", []) or []:
            category_buckets[str(t).strip().lower()] = "static"
        for t in tax.get("movable_small", []) or []:
            category_buckets[str(t).strip().lower()] = "movable_small"
        for t in tax.get("movable_large", []) or []:
            category_buckets[str(t).strip().lower()] = "movable_large"

    all_buckets = ["static", "movable_small", "movable_large"]
    buckets_to_use = all_buckets if args.bucket_mode == "all" else [args.bucket_mode]

    # bucket -> type -> list[mesh_usd_path]
    type_meshes_by_bucket: dict[str, dict[str, list[Path]]] = {b: {} for b in all_buckets}
    type_counts_by_bucket: dict[str, dict[str, int]] = {b: {} for b in all_buckets}

    for meshes_dir in sorted(data_root.glob("kujiale_*/Meshes")):
        if not meshes_dir.is_dir():
            continue
        for mesh_path in sorted(meshes_dir.glob("*.usd")):
            obj_type = _parse_mesh_usd_to_type(mesh_path)
            if not obj_type:
                continue
            bucket = category_buckets.get(obj_type, "static")
            if bucket not in buckets_to_use:
                continue
            type_meshes_by_bucket[bucket].setdefault(obj_type, []).append(mesh_path)
            type_counts_by_bucket[bucket][obj_type] = type_counts_by_bucket[bucket].get(obj_type, 0) + 1

    # Build ordered mesh lists per bucket:
    # - pick up to args.max_categories_per_bucket types by instance count for diversity
    # - interleave meshes across types to avoid over-representing one type
    candidates_by_bucket: dict[str, list[CandidateObject]] = {b: [] for b in buckets_to_use}
    for b in buckets_to_use:
        if not type_meshes_by_bucket[b]:
            continue
        types_sorted = sorted(
            type_meshes_by_bucket[b].keys(),
            key=lambda t: (-type_counts_by_bucket[b].get(t, 0), t),
        )
        if args.max_categories_per_bucket and args.max_categories_per_bucket > 0:
            types_sorted = types_sorted[: args.max_categories_per_bucket]

        meshes_per_type: dict[str, list[Path]] = {}
        for t in types_sorted:
            meshes_per_type[t] = sorted(type_meshes_by_bucket[b][t], key=lambda p: p.stem)

        max_len = max((len(v) for v in meshes_per_type.values()), default=0)
        ordered: list[CandidateObject] = []
        for i in range(max_len):
            for t in types_sorted:
                ml = meshes_per_type.get(t, [])
                if i < len(ml):
                    ordered.append(CandidateObject(category_type=t, bucket=b, mesh_usd_path=str(ml[i])))

        candidates_by_bucket[b] = ordered

    # Basic inventory stats for debugging.
    meta = {
        "data_root": str(data_root),
        "selected_bucket_mode": args.bucket_mode,
        "buckets": {
            b: {
                "num_types": len(type_meshes_by_bucket[b]),
                "num_meshes": sum(type_counts_by_bucket[b].values()),
                "top_types_by_count": sorted(
                    type_counts_by_bucket[b].items(), key=lambda kv: (-kv[1], kv[0])
                )[:10],
            }
            for b in buckets_to_use
        },
    }
    return candidates_by_bucket, meta


def render_one_object(
    stage,
    world: World,
    obj: CandidateObject,
    out_path: Path,
) -> None:
    # Use a fixed prim path for easier scene cleanup.
    prim_path = "/World/ObjSampler/obj"
    xform_prim_parent = "/World/ObjSampler"
    if stage.GetPrimAtPath(prim_path).IsValid():
        stage.RemovePrim(prim_path)
    if stage.GetPrimAtPath(xform_prim_parent).IsValid():
        stage.RemovePrim(xform_prim_parent)  # remove parent container if exists

    # If the stage base layer comes from a remote URL, USD's asset resolver may
    # treat absolute filesystem paths as relative resources.
    # Force local disk resolution via file://.
    usd_path_for_reference = obj.mesh_usd_path
    if isinstance(usd_path_for_reference, str) and usd_path_for_reference.startswith("/"):
        usd_path_for_reference = f"file://{usd_path_for_reference}"

    add_reference_to_stage(usd_path=usd_path_for_reference, prim_path=prim_path)

    # Compute bbox scale from the referenced prim.
    bbox_min, bbox_max, _center = _compute_bbox(stage, prim_path)
    max_extent = _max_extent_from_bounds(bbox_min, bbox_max)
    if max_extent <= 0:
        uniform_scale = 1.0
    else:
        uniform_scale = float(args.target_max_extent) / max_extent

    # Reset transform on wrapper prim by setting position + scale.
    base_pos = np.array([0.0, 0.0, float(args.base_height)], dtype=np.float64)
    SingleXFormPrim(
        prim_path=prim_path,
        name=f"obj_{obj.category_type}",
        position=base_pos,
        reset_xform_properties=True,
        scale=np.array([uniform_scale, uniform_scale, uniform_scale], dtype=np.float64),
    )

    # Compute bbox again to place camera correctly.
    bbox_min2, bbox_max2, center2 = _compute_bbox(stage, prim_path)
    max_extent2 = _max_extent_from_bounds(bbox_min2, bbox_max2)

    # Camera planning: keep it simple but robust.
    # prefer_distance roughly matches manipulation_test camera distance logic.
    if max_extent2 < 0.3:
        prefer_distance = 1.5 + max_extent2 * 1.5
    elif max_extent2 < 1.0:
        prefer_distance = 2.0 + max_extent2 * 1.5
    else:
        prefer_distance = 3.5 + max_extent2 * 0.5

    d = float(prefer_distance) * float(args.camera_distance_multiplier)
    center_np = np.array(center2, dtype=np.float64)
    cam_pos = (center_np + np.array([d, d, d * 0.8], dtype=np.float64)).tolist()

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rep.new_layer():
        cam = rep.create.camera(position=cam_pos, look_at=center2)
        render_product = rep.create.render_product(cam, resolution=(args.render_width, args.render_height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_annot.attach(render_product)

        # Let renderer converge.
        for _ in range(10):
            # Avoid using world.step() after open_stage() because World can be invalidated.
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

    Image.fromarray(img_array).save(out_path)


def stitch_montage(
    tile_paths: list[Path],
    labels: list[str],
    grid_cols: int,
    grid_rows: int,
    tile_w: int,
    tile_h: int,
    out_path: Path,
) -> None:
    canvas_w = grid_cols * tile_w
    canvas_h = grid_rows * tile_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(30, 30, 30))

    # Minimal font handling.
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=30)
    except Exception:
        font = ImageFont.load_default()

    draw = ImageDraw.Draw(canvas)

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

        # Bottom-centered label (category_type only).
        txt = str(label).strip()[:32]
        box_h = 52
        y_box0 = y0 + tile_h - box_h
        draw.rectangle([x0, y_box0, x0 + tile_w, y0 + tile_h], fill=(0, 0, 0))

        # textbbox is more robust than guessing ascent/descent.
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


def main() -> int:
    output_dir = Path(args.output_dir).expanduser().resolve()
    _ensure_dir(output_dir)

    candidates_by_bucket, meta = select_candidates()
    (output_dir / "candidates_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    capacity = int(args.grid_cols * args.grid_rows)

    all_buckets = ["static", "movable_small", "movable_large"]
    buckets_to_render = all_buckets if args.bucket_mode == "all" else [args.bucket_mode]
    for b in buckets_to_render:
        num = len(candidates_by_bucket.get(b, []))
        print(f"[interioragent] bucket={b} available_objects={num} capacity={capacity}")

    # World + stage (Isaac Sim).
    world = World(stage_units_in_meters=1.0)
    world.reset()
    stage = get_current_stage()

    # Load a real environment as background (gridroom / default room etc.).
    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        raise RuntimeError("Could not get Isaac Sim assets root path")
    bg_usd_path = assets_root_path + str(args.background_env_url)
    print(f"[interioragent] Loading background env: {args.background_env_url}")
    if not open_stage(bg_usd_path):
        raise RuntimeError(f"Failed to open background env: {bg_usd_path}")
    stage = get_current_stage()

    ensure_lights()
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    rep.orchestrator.preview()

    for b in buckets_to_render:
        objects = list(candidates_by_bucket.get(b, []))[:capacity]
        if not objects:
            print(f"[interioragent] bucket={b} has no objects, skip.")
            continue

        bucket_dir = output_dir / b
        tile_dir = bucket_dir / "tiles"
        _ensure_dir(tile_dir)

        tile_paths: list[Path] = []
        labels: list[str] = []

        for i, obj in enumerate(objects):
            out_tile = tile_dir / f"{i:02d}_{obj.category_type}.png"
            print(f"[interioragent] render bucket={b} {i+1}/{len(objects)}: {obj.category_type}")
            render_one_object(stage, world, obj, out_tile)
            tile_paths.append(out_tile)
            labels.append(obj.category_type)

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
        print(f"[interioragent] montage saved: {out_montage}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()

