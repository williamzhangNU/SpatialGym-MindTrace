#!/usr/bin/env python3
"""
Render SceneSmith manipuland thumbnails for PPT usage.

Compared to interioragent/internscenes:
- We use SceneSmith DMD parsing (list_manipulands_from_dmd.py) for instances,
  including each model's `model_name` and package path (same as simulation).
- **Preferred (internscenes-style):** reference the house `composed_scene.usd`
  under `/World/ObjSampler/scene`, find the object prim by `model_name` / SDF
  folder / package path, hide the rest of the scene subtree, then scale + render
  like internscenes (`ObjSamplerScale` on the target prim, `target_max_extent`).
- **Fallback (interioragent-style):** if no composed USD is present, reference
  the SDF-declared visual mesh file with `file://` and use uniform bbox scaling
  on `/World/ObjSampler/obj` exactly like interioragent (no extra SDF mesh scale).
- We stitch montages with the same style/parameters as interioragent.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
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
parser.add_argument(
    "--composed-scene-paths",
    type=str,
    default="composed_scene.usd,combined_house/composed_scene.usd",
    help=(
        "Comma-separated relative paths under each scene_dir; first existing file "
        "is referenced at /World/ObjSampler/scene (internscenes-style)."
    ),
)
parser.add_argument(
    "--force-isolated-gltf",
    action="store_true",
    help="Ignore composed_scene.usd and always use interioragent-style glTF reference.",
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


def _local_xml_tag(tag: str) -> str:
    if tag.startswith("{"):
        return tag.split("}", 1)[1]
    return tag


def _first_visual_mesh_from_sdf(sdf_path: Path) -> tuple[Path, np.ndarray]:
    """
    First model `<visual>` with `<geometry><mesh>`: resolve `<uri>` against the
    SDF directory and parse `<scale>` (defaults to 1,1,1). Non-uniform scale
    changes silhouette and must match the SDF to align with simulation.
    """

    tree = ET.parse(sdf_path)
    root = tree.getroot()
    for visual in root.iter():
        if _local_xml_tag(visual.tag) != "visual":
            continue
        mesh_el = None
        for geom in visual:
            if _local_xml_tag(geom.tag) != "geometry":
                continue
            for child in geom:
                if _local_xml_tag(child.tag) == "mesh":
                    mesh_el = child
                    break
            if mesh_el is not None:
                break
        if mesh_el is None:
            continue
        uri_text: str | None = None
        scale_vec = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        for child in mesh_el:
            t = _local_xml_tag(child.tag)
            if t == "uri" and (child.text or "").strip():
                uri_text = child.text.strip()
            elif t == "scale" and (child.text or "").strip():
                parts = child.text.split()
                if len(parts) >= 3:
                    scale_vec = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
        if uri_text:
            resolved = (sdf_path.parent / uri_text).resolve()
            return resolved, scale_vec
    raise ValueError(f"No visual mesh uri in {sdf_path}")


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
    """One manipuland instance from DMD (matches list_manipulands_from_dmd row)."""

    scene_key: str  # e.g. house/scene_047 (subset + scene folder)
    scene_dir: str  # absolute path to scene root (parent of combined_house)
    obj_uid: int
    model_name: str  # DMD add_model name, e.g. bedroom_potted_plant_0
    category_type: str
    bucket: str
    sdf_resolved_path: str
    semantic_asset_name: str
    package_relative_path: str | None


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


def _wait_for_bbox_stability(
    stage: Any,
    prim: Usd.Prim,
    *,
    min_frames: int = 6,
    max_frames: int = 30,
    rel_tol: float = 0.03,
    stable_required: int = 3,
) -> float:
    """
    GLTF reference loading can be asynchronous. Wait until bbox(max) stabilizes
    (within rel_tol) before we measure scale/camera.
    """

    last_max_extent: float | None = None
    stable_count = 0
    last_seen = 0.0

    for i in range(max_frames):
        simulation_app.update()
        bbox_min, bbox_max, _center = _compute_bbox(stage, prim)
        max_extent = _max_extent_from_bounds(bbox_min, bbox_max)
        last_seen = float(max_extent)

        if last_max_extent is None:
            last_max_extent = last_seen
            stable_count = 0
            continue

        denom = max(last_max_extent, 1e-6)
        rel_change = abs(last_seen - last_max_extent) / denom
        if rel_change <= rel_tol:
            stable_count += 1
        else:
            stable_count = 0

        last_max_extent = last_seen

        # Warm-up so we don't prematurely accept transient empty bbox.
        if i + 1 >= min_frames and stable_count >= stable_required:
            break

    return float(last_seen)


def _collect_prims_subtree(stage: Usd.Stage, root_prim: Usd.Prim) -> list[Usd.Prim]:
    root_path = root_prim.GetPath().pathString
    out: list[Usd.Prim] = []
    for prim in stage.Traverse():
        if prim is None or not prim.IsValid():
            continue
        p = prim.GetPath().pathString
        if p == root_path or p.startswith(root_path + "/"):
            out.append(prim)
    return out


def _set_visibility_only(target_prim: Usd.Prim | None, prims_in_subtree: list[Usd.Prim], subtree_root_path: str) -> None:
    """Same logic as internscenes: hide everything under subtree root except target + ancestors/descendants."""

    if target_prim is None:
        return
    target_path = target_prim.GetPath().pathString

    for p in prims_in_subtree:
        prim_path = p.GetPath().pathString
        show = (
            prim_path == target_path
            or prim_path.startswith(target_path + "/")
            or target_path.startswith(prim_path + "/")
            or prim_path == subtree_root_path
        )
        try:
            img = UsdGeom.Imageable(p)
            attr = img.GetVisibilityAttr()
            attr.Set("inherited" if show else "invisible")
        except Exception:
            continue


def _usd_file_to_reference_uri(abs_path: str) -> str:
    if abs_path.startswith("file://"):
        return abs_path
    if abs_path.startswith("/"):
        return f"file://{abs_path}"
    return abs_path


def _resolve_composed_usd(scene_dir: Path) -> Path | None:
    for raw in str(args.composed_scene_paths).split(","):
        rel = raw.strip()
        if not rel:
            continue
        cand = (scene_dir / rel).resolve()
        if cand.is_file():
            return cand
    return None


def _remove_prim_if_valid(stage: Usd.Stage, path: str) -> None:
    p = stage.GetPrimAtPath(path)
    if p and p.IsValid():
        stage.RemovePrim(path)


def _find_scene_visibility_root(stage: Usd.Stage, scene_ref_path: str) -> Usd.Prim:
    """Prefer internscenes-style /root/world or /world; else use scene ref."""

    candidates = [
        f"{scene_ref_path}/root/world",
        f"{scene_ref_path}/world",
        scene_ref_path,
    ]
    for cp in candidates:
        pr = stage.GetPrimAtPath(cp)
        if pr and pr.IsValid() and pr.GetChildren():
            return pr
    pr = stage.GetPrimAtPath(scene_ref_path)
    if pr and pr.IsValid():
        return pr
    raise RuntimeError(f"Invalid scene reference prim: {scene_ref_path}")


def _scenesmith_target_match_needles(cand: CandidateObject) -> list[str]:
    needles: list[str] = []
    if cand.model_name:
        needles.append(cand.model_name)
        needles.append(cand.model_name.replace("::", "_"))
    sdf_parent = Path(cand.sdf_resolved_path).parent.name
    if sdf_parent:
        needles.append(sdf_parent)
    pr = cand.package_relative_path or ""
    if pr:
        needles.append(pr)
        if "manipuland/sdf/" in pr:
            needles.append(pr.split("manipuland/sdf/", 1)[-1])
    # de-dupe, longest first for scoring
    seen: set[str] = set()
    out: list[str] = []
    for n in sorted({x for x in needles if x}, key=lambda s: -len(s)):
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _find_scenesmith_target_prim(stage: Usd.Stage, scene_ref_path: str, cand: CandidateObject) -> Usd.Prim | None:
    needles = _scenesmith_target_match_needles(cand)
    if not needles:
        return None
    best_score = 0
    candidates: list[Usd.Prim] = []
    prefix = scene_ref_path if scene_ref_path.endswith("/") else scene_ref_path + "/"
    for prim in stage.Traverse():
        if prim is None or not prim.IsValid():
            continue
        ps = prim.GetPath().pathString
        if ps != scene_ref_path and not ps.startswith(prefix):
            continue
        score = max((len(n) for n in needles if n in ps), default=0)
        if score <= 0:
            continue
        if score > best_score:
            best_score = score
            candidates = [prim]
        elif score == best_score:
            candidates.append(prim)
    if not candidates:
        return None
    return min(candidates, key=lambda pr: len(pr.GetPath().pathString.split("/")))


def make_camera_and_render_scene_object(stage: Any, world: World, target_prim: Usd.Prim, out_path: Path) -> None:
    """internscenes-style: temporary ObjSamplerScale on target, same camera math as interioragent."""

    op_suffix = "ObjSamplerScale"
    scale_attr_name = f"xformOp:scale:{op_suffix}"
    try:
        bounds_min, bounds_max, center = _compute_bbox(stage, target_prim)
        max_extent = _max_extent_from_bounds(bounds_min, bounds_max)
        if max_extent <= 0:
            max_extent = 1e-6

        uniform_scale = float(args.target_max_extent) / float(max_extent)

        xformable = UsdGeom.Xformable(target_prim)
        prev_attr = target_prim.GetAttribute(scale_attr_name)
        op_order_attr = target_prim.GetAttribute("xformOpOrder")
        op_order = op_order_attr.Get() if op_order_attr and op_order_attr.IsValid() else []
        op_exists = (scale_attr_name in (op_order or [])) or bool(prev_attr and prev_attr.IsValid())
        prev_val = prev_attr.Get() if op_exists and prev_attr and prev_attr.IsValid() else None
        prev_existed = op_exists

        try:
            if not op_exists:
                xformable.AddScaleOp(opSuffix=op_suffix).Set(
                    Gf.Vec3f(uniform_scale, uniform_scale, uniform_scale)
                )
            else:
                if prev_attr and prev_attr.IsValid():
                    prev_attr.Set(Gf.Vec3f(uniform_scale, uniform_scale, uniform_scale))
                else:
                    try:
                        xformable.AddScaleOp(opSuffix=op_suffix).Set(
                            Gf.Vec3f(uniform_scale, uniform_scale, uniform_scale)
                        )
                    except Exception:
                        pass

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
                f"[scenesmith]   scene bbox(max) before={max_extent:.4f} after={max_extent2:.4f} "
                f"scale={uniform_scale:.3f} cam_dist={d:.4f} -> {out_path.name}",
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
                    rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)
                )

            if img_array.dtype != np.uint8:
                max_val = float(img_array.max()) if img_array.size > 0 else 1.0
                img_array = (
                    (img_array * 255.0).astype(np.uint8) if max_val <= 1.0 else img_array.astype(np.uint8)
                )

            Image.fromarray(img_array).save(out_path)
        finally:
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
        print(f"[scenesmith] ERROR make_camera_and_render_scene_object: {e}", flush=True)
        raise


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

        subset = scene_dir.parent.name
        scene_key = f"{subset}/{scene_dir.name}"
        instances = _list_manipulands_for_scene(scene_dir=scene_dir, welded=bool(args.welded))
        for obj_uid, inst in enumerate(instances):
            sdf_resolved_path = inst.get("sdf_resolved_path")
            if not sdf_resolved_path:
                continue
            semantic = _semantic_from_sdf_path(str(sdf_resolved_path))
            # label == semantic, so it always matches the underlying asset.
            category_type = semantic
            bucket = "sampleable"
            model_name = str(inst.get("model_name") or "").strip()
            pkg_rel = inst.get("package_relative_path")
            pkg_s = str(pkg_rel).replace("\\", "/") if pkg_rel else None
            per_bucket_cat[bucket].setdefault(category_type, []).append(
                CandidateObject(
                    scene_key=scene_key,
                    scene_dir=str(scene_dir.resolve()),
                    obj_uid=obj_uid,
                    model_name=model_name,
                    category_type=category_type,
                    bucket=bucket,
                    sdf_resolved_path=str(sdf_resolved_path),
                    semantic_asset_name=semantic,
                    package_relative_path=pkg_s,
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
        "composed_scene_paths": str(args.composed_scene_paths),
        "force_isolated_gltf": bool(args.force_isolated_gltf),
    }
    return per_bucket_ordered, debug


def render_one_object_gltf_interioragent(
    stage: Any, world: World, cand: CandidateObject, out_tile: Path, prim_idx: int = 0
) -> None:
    """
    interioragent-style: reference visual mesh at a unique prim path, uniform bbox scale only.
    Uses SDF first <visual> <mesh> <uri> when parseable (same file SDF names).

    prim_idx must increment with every call so that each GLTF is loaded at a fresh USD path.
    All SceneSmith GLTFs share the same internal node name (geometry_0.001 or geometry_0.002);
    reusing the same prim path causes Isaac Sim to reuse the previous mesh geometry while only
    updating the material, producing wrong shape with correct texture.
    """

    prim_path = f"/World/ObjSampler/obj_{prim_idx:04d}"
    xform_prim_parent = "/World/ObjSampler"

    # Remove the immediately preceding prim (idx-1) to avoid accumulating stale prims,
    # while keeping idx-2 and earlier already gone.
    if prim_idx > 0:
        _remove_prim_if_valid(stage, f"/World/ObjSampler/obj_{prim_idx - 1:04d}")
    _remove_prim_if_valid(stage, "/World/ObjSampler/scene")

    sdf_path = Path(cand.sdf_resolved_path).expanduser().resolve()
    try:
        mesh_path, _ = _first_visual_mesh_from_sdf(sdf_path)
    except (ValueError, ET.ParseError):
        mesh_path = sdf_path.with_suffix(".gltf")
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Missing visual mesh for {sdf_path}: {mesh_path}")

    mesh_uri = _usd_file_to_reference_uri(str(mesh_path))
    add_reference_to_stage(usd_path=mesh_uri, prim_path=prim_path)

    target_prim = stage.GetPrimAtPath(prim_path)
    if not target_prim or not target_prim.IsValid():
        raise RuntimeError(f"Target prim invalid after add_reference: {prim_path}")

    _wait_for_bbox_stability(stage, target_prim, min_frames=6, max_frames=30)

    bbox_min, bbox_max, _center = _compute_bbox(stage, target_prim)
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

    simulation_app.update()
    bbox_min2, bbox_max2, center2 = _compute_bbox(stage, target_prim)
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

    print(
        f"[scenesmith]   gltf bbox(max) before={float(max_extent):.4f} after={float(max_extent2):.4f} "
        f"scale={float(uniform_scale):.3f} cam_dist={float(d):.4f} -> {out_tile.name}",
        flush=True,
    )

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

        scene_ref_prim_path = "/World/ObjSampler/scene"
        current_scene_key: str | None = None
        cached_vis_root_path: str = ""
        cached_subtree_prims: list[Usd.Prim] = []
        gltf_prim_idx: int = 0  # increments each time the gltf fallback path is used

        # Render until we fill the grid capacity.
        for cand in candidates:
            if len(tile_paths) >= capacity:
                break
            out_tile = tile_dir / f"{len(tile_paths):02d}_{cand.category_type}.png"
            try:
                print(
                    f"[scenesmith] render bucket={b} tile={len(tile_paths)+1}/{len(candidates)} "
                    f"scene={cand.scene_key} model={cand.model_name!r} cat={cand.category_type} "
                    f"semantic={cand.semantic_asset_name}",
                    flush=True,
                )
                scene_dir = Path(cand.scene_dir)
                composed = None if args.force_isolated_gltf else _resolve_composed_usd(scene_dir)
                rendered_via_scene = False

                if composed is not None:
                    need_reload = current_scene_key != cand.scene_key or not stage.GetPrimAtPath(
                        scene_ref_prim_path
                    ).IsValid()
                    if need_reload:
                        _remove_prim_if_valid(stage, "/World/ObjSampler/obj")
                        _remove_prim_if_valid(stage, scene_ref_prim_path)
                        add_reference_to_stage(
                            usd_path=_usd_file_to_reference_uri(str(composed.resolve())),
                            prim_path=scene_ref_prim_path,
                        )
                        for _ in range(10):
                            simulation_app.update()
                        vis_root = _find_scene_visibility_root(stage, scene_ref_prim_path)
                        cached_vis_root_path = vis_root.GetPath().pathString
                        cached_subtree_prims = _collect_prims_subtree(stage, vis_root)
                        current_scene_key = cand.scene_key
                        print(f"[scenesmith] composed_scene -> {composed}", flush=True)

                    target_prim = _find_scenesmith_target_prim(stage, scene_ref_prim_path, cand)
                    if target_prim is not None and target_prim.IsValid():
                        _set_visibility_only(target_prim, cached_subtree_prims, cached_vis_root_path)
                        make_camera_and_render_scene_object(stage, world, target_prim, out_tile)
                        rendered_via_scene = True
                    else:
                        print(
                            f"[scenesmith] WARN no USD prim matched model={cand.model_name!r} "
                            f"under {scene_ref_prim_path}; fallback glTF",
                            flush=True,
                        )

                if not rendered_via_scene:
                    render_one_object_gltf_interioragent(stage, world, cand, out_tile, prim_idx=gltf_prim_idx)
                    gltf_prim_idx += 1

                tile_paths.append(out_tile)
                labels.append(cand.category_type)
            except Exception as e:
                print(
                    f"[scenesmith] WARN failed render scene={cand.scene_key} cat={cand.category_type} "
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

