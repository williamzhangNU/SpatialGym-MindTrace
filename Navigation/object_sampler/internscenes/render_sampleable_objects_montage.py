#!/usr/bin/env python3
"""
Render Interior object-like thumbnails for InternScenes-Gen.

Output format (same as interioragent):
- outputs/objects/<bucket>/tiles/*.png
- outputs/objects/<bucket>/montage_<bucket>_<grid_rows>x<grid_cols>.png

Implementation notes:
- We isolate a single object by toggling USD visibility for prims under the
  referenced InternScenes `world` container (walls/floor live there).
- Object instance mapping:
  - Each layout entry has `model_uid` like `..._spawn_asset(3802115)`.
  - In composed_scene.usd, the corresponding child prim name contains
    `spawn_asset_<3802115>`.
  - We map `spawn_token -> prim` using regex, which avoids brittle idx/id assumptions.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import carb.settings
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from isaacsim import SimulationApp


parser = argparse.ArgumentParser(description="Render InternScenes-Gen sampleable objects montage.")
parser.add_argument(
    "--data-root",
    type=str,
    default="/home/user/jingwen/Data/test_subset/internscenes-gen",
    help="InternScenes-Gen root containing room_type/scene_index folders.",
)
parser.add_argument(
    "--rules",
    type=str,
    default=str(Path(__file__).resolve().parent / "category_sampling_rules.json"),
    help="category_sampling_rules.json containing category_buckets mapping.",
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
    default=1.1,
    help="After scaling-equivalent, aim max bbox dimension <= this value (meters).",
)
parser.add_argument(
    "--camera-distance-multiplier",
    type=float,
    default=0.5,
    help="Multiply camera distance to make object appear larger.",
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
    "--headless",
    action="store_true",
    help="Run Isaac Sim in headless mode.",
)

args, _ = parser.parse_known_args()

simulation_app = SimulationApp({"headless": bool(args.headless)})

import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, open_stage, get_current_stage  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402


_SPAWN_TOKEN_FROM_MODEL_UID_RE = re.compile(r"spawn_asset\((\d+)\)", re.IGNORECASE)
_SPAWN_TOKEN_FROM_PRIM_NAME_RE = re.compile(r"spawn_asset[_]*([0-9]+)", re.IGNORECASE)
_MODEL_UID_TAIL_NUMBER_RE = re.compile(r"(\d+)\s*$", re.IGNORECASE)
_OBJ_PRIM_CHILD_RE = re.compile(r"^_(\d+)_([A-Za-z0-9]+)_")


@dataclass(frozen=True)
class CandidateObject:
    scene_id: str  # e.g. bedroom/10038
    obj_id: int  # layout id starting from 1
    category_type: str
    bucket: str
    lookup_mode: str  # "spawn_asset" or "tail_number"
    lookup_token: str  # digits used for prim lookup


def _load_rules(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_bbox(stage, prim: Usd.Prim) -> tuple[list[float], list[float], list[float]]:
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
    size = [bounds_max[0] - bounds_min[0], bounds_max[1] - bounds_min[1], bounds_max[2] - bounds_min[2]]
    return float(max(abs(size[0]), abs(size[1]), abs(size[2])))


def ensure_lights() -> None:
    """Simple stable lighting for thumbnails."""
    stage = get_current_stage()

    dome_path = Sdf.Path("/World/ObjSampler_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    # Keep lighting aligned with interioragent for comparable thumbnails.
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

    rotate_xyz = (25.0, 0.0, 160.0)
    dist_prim = stage.GetPrimAtPath(dist_path)
    if dist_prim:
        xform = UsdGeom.Xformable(dist_prim)
        if not dist_prim.HasAttribute("xformOp:rotateXYZ"):
            xform.AddRotateXYZOp()
        dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*rotate_xyz))


def _iter_scene_ids(data_root: Path) -> Iterable[str]:
    # room_type / scene_index
    count = 0
    for room_type_dir in sorted(data_root.iterdir()):
        if not room_type_dir.is_dir():
            continue
        for scene_dir in sorted(room_type_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene_index = scene_dir.name
            scene_id = f"{room_type_dir.name}/{scene_index}"
            yield scene_id
            count += 1
            if count >= args.max_scenes:
                return


def select_candidates() -> dict[str, list[CandidateObject]]:
    rules = _load_rules(Path(args.rules).expanduser().resolve())
    category_buckets: dict[str, str] = rules.get("category_buckets") or {}
    if not category_buckets:
        raise RuntimeError(f"Invalid rules: missing category_buckets in {args.rules}")

    buckets_all = ["static", "movable_small", "movable_large"]
    buckets_to_render = buckets_all if args.bucket_mode == "all" else [args.bucket_mode]

    # per_bucket_cat[bucket][category_type] -> list of CandidateObject
    per_bucket_cat: dict[str, dict[str, list[CandidateObject]]] = {b: {} for b in buckets_to_render}
    capacity = int(args.grid_rows * args.grid_cols)
    # We may skip some candidates during rendering if we cannot find a matching prim.
    # Produce a larger candidate list so we can still fill the montage capacity.
    max_candidates_per_bucket = max(capacity, capacity * 5)

    data_root = Path(args.data_root).expanduser().resolve()
    for scene_id in _iter_scene_ids(data_root):
        room_type, scene_index = scene_id.split("/", 1)
        layout_path = data_root / room_type / scene_index / "layout.json"
        if not layout_path.exists():
            continue
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        for ent in layout:
            category = str(ent.get("category", "")).strip().lower()
            obj_id = int(ent.get("id"))
            model_uid = str(ent.get("model_uid", "") or "").strip()
            spawn_m = _SPAWN_TOKEN_FROM_MODEL_UID_RE.search(model_uid)
            lookup_mode = "spawn_asset" if spawn_m else "tail_number"
            if spawn_m:
                lookup_token = spawn_m.group(1)
            else:
                tail_m = _MODEL_UID_TAIL_NUMBER_RE.search(model_uid)
                if not tail_m:
                    continue
                lookup_token = tail_m.group(1)
            if not category:
                continue
            bucket = category_buckets.get(category, "static")
            if bucket not in buckets_to_render:
                continue
            per_bucket_cat[bucket].setdefault(category, []).append(
                CandidateObject(
                    scene_id=scene_id,
                    obj_id=obj_id,
                    category_type=category,
                    bucket=bucket,
                    lookup_mode=lookup_mode,
                    lookup_token=lookup_token,
                )
            )

    # Interleave across categories to increase diversity.
    per_bucket_ordered: dict[str, list[CandidateObject]] = {b: [] for b in buckets_to_render}
    for bucket in buckets_to_render:
        cat_map = per_bucket_cat[bucket]
        if not cat_map:
            continue
        # Prefer categories with more instances first.
        cats_sorted = sorted(cat_map.keys(), key=lambda c: (-len(cat_map[c]), c))
        max_len = max((len(cat_map[c]) for c in cats_sorted), default=0)
        # Step 1: pick one instance from as many categories as we can fit.
        ordered: list[CandidateObject] = []
        used_first_idx: set[int] = set()
        target_len = max_candidates_per_bucket
        for cat in cats_sorted:
            if len(ordered) >= target_len:
                break
            lst = cat_map.get(cat, [])
            if not lst:
                continue
            ordered.append(lst[0])
            used_first_idx.add(0)

        # Step 2: fill the rest with round-robin across categories.
        if len(ordered) < target_len:
            for i in range(1, max_len):
                for cat in cats_sorted:
                    if len(ordered) >= target_len:
                        break
                    lst = cat_map.get(cat, [])
                    if i < len(lst):
                        ordered.append(lst[i])
                if len(ordered) >= target_len:
                    break

        per_bucket_ordered[bucket] = ordered[:target_len]

    return per_bucket_ordered


def _usd_file_to_reference_uri(abs_path: str) -> str:
    if abs_path.startswith("file://"):
        return abs_path
    if abs_path.startswith("/"):
        return f"file://{abs_path}"
    return abs_path


def _find_object_prims_by_lookup_token(
    stage,
    scene_ref_prim_path: str,
) -> tuple[dict[str, dict[str, Usd.Prim]], dict[str, dict[str, Usd.Prim]], Usd.Prim]:
    """
    Build mapping(s) for prim lookup under internscenes world container.

    Returns:
      - spawn_to_cat_to_prim: spawn_asset digit -> category_token -> prim
      - tail_to_cat_to_prim: last-number token from the model_uid digit tail -> category_token -> prim
      - world_prim: the container prim (where walls/floor live) under the ref.
    """
    # When referencing the InternScenes-Gen composed_scene.usd into a prim path,
    # the crate's pseudo-root isn't preserved as "/root/...".
    # We observed the object container at either:
    #   <ref>/root/world
    #   <ref>/world
    # Choose the one that actually has children matching our naming convention.
    world_path_candidates = [
        f"{scene_ref_prim_path}/root/world",
        f"{scene_ref_prim_path}/world",
    ]
    world_prim: Usd.Prim | None = None
    for wp in world_path_candidates:
        pr = stage.GetPrimAtPath(wp)
        if not pr or not pr.IsValid():
            continue
        # quick sanity: do we have any child with a spawn_token or a trailing number?
        has_match = False
        for ch in pr.GetChildren():
            nm = ch.GetName()
            if _SPAWN_TOKEN_FROM_PRIM_NAME_RE.search(nm):
                has_match = True
                break
            tail_m = _MODEL_UID_TAIL_NUMBER_RE.search(nm)
            if tail_m:
                has_match = True
                break
        if has_match:
            world_prim = pr
            break
    assert world_prim is not None
    if not world_prim.IsValid():
        raise RuntimeError(
            "Could not find internscenes object container under candidates: "
            + ", ".join(world_path_candidates)
        )

    spawn_to_cat_to_prim: dict[str, dict[str, Usd.Prim]] = {}
    tail_to_cat_to_prim: dict[str, dict[str, Usd.Prim]] = {}
    for child in world_prim.GetChildren():
        name = child.GetName()
        cat_token = ""
        mcat = _OBJ_PRIM_CHILD_RE.match(name)
        if mcat:
            cat_token = str(mcat.group(2)).strip().lower()
        m = _SPAWN_TOKEN_FROM_PRIM_NAME_RE.search(name)
        if not m:
            tail_m = _MODEL_UID_TAIL_NUMBER_RE.search(name)
            if tail_m:
                token = tail_m.group(1)
                # category token may be empty; still store to allow fallback.
                tail_to_cat_to_prim.setdefault(token, {})[cat_token] = child
            continue
        spawn_token = m.group(1)
        spawn_to_cat_to_prim.setdefault(spawn_token, {})[cat_token] = child
        # Also fill tail map (some spawn-based names still end with spawn digits).
        tail_m = _MODEL_UID_TAIL_NUMBER_RE.search(name)
        if tail_m:
            token = tail_m.group(1)
            tail_to_cat_to_prim.setdefault(token, {})[cat_token] = child
    return spawn_to_cat_to_prim, tail_to_cat_to_prim, world_prim


def _collect_prims_under_world(stage, world_prim: Usd.Prim) -> list[Usd.Prim]:
    world_path = world_prim.GetPath().pathString
    out: list[Usd.Prim] = []
    for prim in stage.Traverse():
        if prim is None or not prim.IsValid():
            continue
        p = prim.GetPath().pathString
        if p == world_path or p.startswith(world_path + "/"):
            out.append(prim)
    return out


def _set_visibility_only(target_prim: Usd.Prim | None, prims_under_world: list[Usd.Prim], world_path: str) -> None:
    """
    Hide everything under `world_prim` except `target_prim` subtree.

    Implementation detail:
      - Ancestors of target must remain visible, otherwise target's subtree is effectively hidden.
    """
    if target_prim is None:
        return
    target_path = target_prim.GetPath().pathString

    for p in prims_under_world:
        prim_path = p.GetPath().pathString
        # Show when:
        # - prim is the target itself
        # - prim is a descendant of target (target_path is a prefix of prim_path)
        # - prim is an ancestor of target (prim_path is a prefix of target_path)
        show = (
            prim_path == target_path
            or prim_path.startswith(target_path + "/")
            or target_path.startswith(prim_path + "/")
            or prim_path == world_path
        )
        try:
            img = UsdGeom.Imageable(p)
            attr = img.GetVisibilityAttr()
            attr.Set("inherited" if show else "invisible")
        except Exception:
            # Non-imageable prims don't support visibility; ignore.
            continue


def make_camera_and_render(
    stage,
    world: World,
    target_prim: Usd.Prim,
    out_path: Path,
) -> None:
    try:
        # Temporarily apply uniform scale to the target prim itself.
        #
        # Unlike `interioragent`, where we reference a single mesh USD and
        # scale it via a wrapper prim, here we reference a whole composed
        # scene and need to mutate the USD xform ops on the selected prim
        # for accurate "scaled object" thumbnails.
        #
        # We add a dedicated scale op with a unique suffix, then revert it
        # after capture to avoid affecting later tiles.
        bounds_min, bounds_max, center = _compute_bbox(stage, target_prim)
        max_extent = _max_extent_from_bounds(bounds_min, bounds_max)
        if max_extent <= 0:
            max_extent = 1e-6

        uniform_scale = float(args.target_max_extent) / float(max_extent)

        xformable = UsdGeom.Xformable(target_prim)
        op_suffix = "ObjSamplerScale"
        # Common USD op name format: xformOp:scale:<suffix>
        scale_attr_name = f"xformOp:scale:{op_suffix}"
        prev_attr = target_prim.GetAttribute(scale_attr_name)
        # Some previous tiles might have left the op in xformOpOrder even if we didn't
        # reliably remove it. Detect existence via op order first, then via attribute.
        op_order_attr = target_prim.GetAttribute("xformOpOrder")
        op_order = op_order_attr.Get() if op_order_attr and op_order_attr.IsValid() else []
        op_exists = (scale_attr_name in (op_order or [])) or bool(prev_attr and prev_attr.IsValid())
        prev_val = prev_attr.Get() if op_exists and prev_attr and prev_attr.IsValid() else None
        prev_existed = op_exists

        try:
            if not op_exists:
                # Add once; subsequent tiles should update the value only.
                xformable.AddScaleOp(opSuffix=op_suffix).Set(
                    Gf.Vec3f(uniform_scale, uniform_scale, uniform_scale)
                )
            else:
                # Attribute should exist after we detect op_exists; still guard best-effort.
                if prev_attr and prev_attr.IsValid():
                    prev_attr.Set(Gf.Vec3f(uniform_scale, uniform_scale, uniform_scale))
                else:
                    # Best-effort: re-add (should not happen with op_exists) but avoid crash.
                    try:
                        xformable.AddScaleOp(opSuffix=op_suffix).Set(
                            Gf.Vec3f(uniform_scale, uniform_scale, uniform_scale)
                        )
                    except Exception:
                        pass

            # Recompute bbox after scaling so camera planning matches the scaled size.
            bounds_min2, bounds_max2, center2 = _compute_bbox(stage, target_prim)
            max_extent2 = _max_extent_from_bounds(bounds_min2, bounds_max2)
            if max_extent2 <= 0:
                max_extent2 = 1e-6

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

            print(
                f"[internscenes-gen]   bbox(max) before={max_extent:.4f} after={max_extent2:.4f} "
                f"scale={uniform_scale:.3f} center={center2} cam_dist={d:.4f} -> {out_path.name}",
                flush=True,
            )

            rep.orchestrator.set_capture_on_play(False)
            with rep.new_layer():
                cam = rep.create.camera(position=cam_pos, look_at=center2)
                render_product = rep.create.render_product(
                    cam, resolution=(args.render_width, args.render_height)
                )
                rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
                rgb_annot.attach(render_product)

                for _ in range(8):
                    simulation_app.update()

                rep.orchestrator.step(rt_subframes=4)
                rgb_data = rgb_annot.get_data()
                rgb_annot.detach()

            if isinstance(rgb_data, np.ndarray):
                img_array = rgb_data
            else:
                img_array = (
                    rgb_data.cpu().numpy()
                    if hasattr(rgb_data, "cpu")
                    else np.array(rgb_data)
                )

            if img_array.dtype != np.uint8:
                max_val = float(img_array.max()) if img_array.size > 0 else 1.0
                img_array = (
                    (img_array * 255.0).astype(np.uint8)
                    if max_val <= 1.0
                    else img_array.astype(np.uint8)
                )

            Image.fromarray(img_array).save(out_path)
            print(f"[internscenes-gen]   saved {out_path}", flush=True)
        finally:
            # Revert the temporary scale op:
            # - if it existed before, restore the previous value
            # - otherwise set to identity (1,1,1) so it has no effect even if op order remains
            cur_attr = target_prim.GetAttribute(scale_attr_name)
            if prev_existed and prev_attr and prev_attr.IsValid() and prev_val is not None:
                try:
                    prev_attr.Set(prev_val)
                except Exception:
                    pass
            elif cur_attr and cur_attr.IsValid():
                try:
                    cur_attr.Set(Gf.Vec3f(1.0, 1.0, 1.0))
                except Exception:
                    pass
    except Exception as e:
        print(f"[internscenes-gen] ERROR make_camera_and_render: {e}", flush=True)
        raise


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
            text_w, text_h = tile_w // 2, 20
        x_text = x0 + (tile_w - text_w) // 2
        y_text = y_box0 + (box_h - text_h) // 2
        draw.text((x_text, y_text), txt, fill=(255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    output_root = Path(__file__).resolve().parent / "outputs/objects"
    output_root.mkdir(parents=True, exist_ok=True)

    candidates_by_bucket = select_candidates()
    capacity = int(args.grid_rows * args.grid_cols)
    debug = {
        "capacity": capacity,
        "bucket_counts": {b: len(candidates_by_bucket.get(b, [])) for b in ["static", "movable_small", "movable_large"]},
        "max_scenes_scanned": args.max_scenes,
    }
    try:
        (output_root / "candidates_debug.json").write_text(
            json.dumps(debug, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass
    for b in candidates_by_bucket.keys():
        print(
            f"[internscenes-gen] bucket={b} selected={len(candidates_by_bucket[b])}/{capacity}",
            flush=True,
        )

    world = World(stage_units_in_meters=1.0)
    world.reset()
    stage = get_current_stage()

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

    all_buckets = ["static", "movable_small", "movable_large"]
    buckets_to_render = all_buckets if args.bucket_mode == "all" else [args.bucket_mode]
    # Cap to grid capacity per bucket
    for b in buckets_to_render:
        candidates = list(candidates_by_bucket.get(b, []))
        if not candidates:
            continue

        bucket_dir = output_root / b
        tile_dir = bucket_dir / "tiles"
        tile_dir.mkdir(parents=True, exist_ok=True)

        tile_paths: list[Path] = []
        labels: list[str] = []

        # Scene reference bookkeeping
        scene_ref_prim_path = "/World/ObjSampler/scene"
        current_scene_id: str | None = None
        id_to_prim: dict[int, Usd.Prim] = {}
        world_children: list[Usd.Prim] = []

        all_world_prims: list[Usd.Prim] = []
        world_path_str: str = ""

        for i, cand in enumerate(candidates):
            if len(tile_paths) >= capacity:
                break
            if cand.scene_id != current_scene_id:
                # Load the new composed_scene into stage.
                if stage.GetPrimAtPath(scene_ref_prim_path).IsValid():
                    stage.RemovePrim(scene_ref_prim_path)

                room_type, scene_index = cand.scene_id.split("/", 1)
                composed_usd = Path(args.data_root) / room_type / scene_index / "composed_scene.usd"
                composed_usd_abs = str(composed_usd.expanduser().resolve())
                composed_usd_ref_uri = _usd_file_to_reference_uri(composed_usd_abs)

                add_reference_to_stage(usd_path=composed_usd_ref_uri, prim_path=scene_ref_prim_path)
                stage = get_current_stage()

                spawn_to_cat_to_prim, tail_to_cat_to_prim, world_prim = _find_object_prims_by_lookup_token(
                    stage, scene_ref_prim_path=scene_ref_prim_path
                )
                print(
                    f"[internscenes-gen] scene_loaded={cand.scene_id} num_spawn_prims={len(spawn_to_cat_to_prim)}",
                    flush=True,
                )
                world_path_str = world_prim.GetPath().pathString
                all_world_prims = _collect_prims_under_world(stage, world_prim)
                current_scene_id = cand.scene_id

            # Hide everything except target prim.
            cat_wanted = str(cand.category_type).strip().lower()
            if cand.lookup_mode == "spawn_asset":
                token_map = spawn_to_cat_to_prim.get(cand.lookup_token, {})
            else:
                token_map = tail_to_cat_to_prim.get(cand.lookup_token, {})

            target_prim = token_map.get(cat_wanted)
            if target_prim is None and token_map:
                # Fallback: take any prim for this token.
                target_prim = next(iter(token_map.values()), None)
            if target_prim is None:
                print(
                    f"[internscenes-gen] WARN: missing prim for lookup_mode={cand.lookup_mode} token={cand.lookup_token} obj_id={cand.obj_id} cat={cand.category_type} scene={cand.scene_id}",
                    flush=True,
                )
                continue
            _set_visibility_only(target_prim, all_world_prims, world_path_str)

            out_tile = tile_dir / f"{len(tile_paths):02d}_{cand.category_type}.png"
            print(
                f"[internscenes-gen] render bucket={b} tile={len(tile_paths)+1}/{len(candidates)}: {cand.scene_id} id={cand.obj_id} cat={cand.category_type}",
                flush=True,
            )
            make_camera_and_render(stage, world, target_prim, out_tile)
            tile_paths.append(out_tile)
            labels.append(cand.category_type)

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
        print(f"[internscenes-gen] saved {out_montage}", flush=True)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()

