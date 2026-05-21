"""Render every table / desk asset from all three scene datasets.

Isaac Lab pipeline (``SimulationContext`` + ``RenderCfg(rendering_mode="quality")``)
so the look matches the SpatialGym task envs. Lighting / background reuse the
``object_sampler`` montage recipe: an Isaac grid environment backdrop plus a
dome + distant light pair.

One 3/4 view per table. Per-table tiles are written to ``outputs/tables/tiles/``
and a manifest to ``outputs/tables/tables_manifest.json``; ``build_tables_html.py``
turns the manifest into a single browsable page.

Run via ``run_render_tables.sh`` (Isaac Sim python).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

# -- CLI (before any omni.* / isaaclab.sim imports) --
parser = argparse.ArgumentParser(description="Render all dataset tables.")
parser.add_argument(
    "--data-root", type=str, default="/home/user/jingwen/Data/test_subset",
    help="Root containing interioragent / internscenes-gen / scenesmith.",
)
parser.add_argument(
    "--out-dir", type=str,
    default=str(Path(__file__).resolve().parent / "outputs/tables"),
    help="Output directory for tiles + manifest.",
)
parser.add_argument("--res", type=int, default=800, help="Square render resolution (px).")
parser.add_argument(
    "--target-extent", type=float, default=1.6,
    help="Uniform-scale every table so its max bbox dimension is this (meters).",
)
parser.add_argument(
    "--render-warmup", type=int, default=12,
    help="Render frames before capture (RTX quality needs convergence).",
)
parser.add_argument(
    "--limit", type=int, default=0,
    help="Render only the first N tables (0 = all). For quick smoke tests.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# -- Post-launch imports --
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg  # noqa: E402

from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_sources import TableAsset, discover_all_tables  # noqa: E402

GRID_ENV_URL = "/Isaac/Environments/Grid/default_environment.usd"
_TAIL_DIGITS_RE = re.compile(r"(\d+)\s*$")
_SPAWN_TOKEN_RE = re.compile(r"spawn_asset[_(]*([0-9]+)", re.IGNORECASE)
_CHILD_CAT_RE = re.compile(r"^_(\d+)_([A-Za-z0-9]+)_")


# --------------------------------------------------------------------------
# Bounding-box + camera helpers (shared recipe with the object_sampler montages)
# --------------------------------------------------------------------------

def _bbox(stage: Usd.Stage, prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-aligned bbox of ``prim``: returns (min, max, center)."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo = np.array([rng.GetMin()[i] for i in range(3)], dtype=np.float64)
    hi = np.array([rng.GetMax()[i] for i in range(3)], dtype=np.float64)
    return lo, hi, (lo + hi) * 0.5


def _max_extent(lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.max(np.abs(hi - lo)))


def _plan_camera(center: np.ndarray, max_extent: float) -> np.ndarray:
    """3/4-view eye position for an object of the given size (montage math)."""
    if max_extent < 0.3:
        prefer = 1.5 + max_extent * 1.5
    elif max_extent < 1.0:
        prefer = 2.0 + max_extent * 1.5
    else:
        prefer = 3.5 + max_extent * 0.5
    d = prefer * 0.5  # camera_distance_multiplier from the montage scripts
    return center + np.array([d, d, d * 0.8], dtype=np.float64)


# --------------------------------------------------------------------------
# Scene setup — background + lights + camera
# --------------------------------------------------------------------------

def _add_lights(stage: Usd.Stage) -> None:
    """Dome + distant light, matching the object_sampler montage recipe."""
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/RenderDomeLight"))
    dome.CreateIntensityAttr(1.5)
    dome.CreateExposureAttr(9.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    dist = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/RenderDistantLight"))
    dist.CreateIntensityAttr(2.0)
    dist.CreateExposureAttr(10.0)
    dist.CreateAngleAttr(0.53)
    dist_prim = dist.GetPrim()
    UsdGeom.Xformable(dist_prim).AddRotateXYZOp()
    dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(25.0, 0.0, 160.0))


def setup_scene() -> tuple[SimulationContext, Camera, Usd.Stage]:
    """Build the sim, backdrop, lights and a single render camera."""
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 60.0, device=args.device)
    sim_cfg.render = sim_utils.RenderCfg(rendering_mode="quality")
    sim = SimulationContext(sim_cfg)

    stage = sim.stage
    assets_root = get_assets_root_path()
    if assets_root is None:
        raise RuntimeError("Could not resolve Isaac Sim assets root path.")
    add_reference_to_stage(usd_path=assets_root + GRID_ENV_URL, prim_path="/World/Background")
    _add_lights(stage)

    camera = Camera(CameraCfg(
        prim_path="/World/RenderCamera",
        update_period=0.0,
        height=args.res,
        width=args.res,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 1.0e6),
        ),
    ))

    sim.reset()
    return sim, camera, stage


# --------------------------------------------------------------------------
# Asset loading — one function per `kind`
# --------------------------------------------------------------------------

def _file_uri(path: str) -> str:
    return f"file://{path}" if path.startswith("/") else path


def _asset_prim(idx: int) -> str:
    """Per-table prim path.

    Every table is referenced at a *unique* path: glTF-derived USDs share
    internal mesh-prim names, so referencing different assets at one fixed path
    makes Isaac Sim reuse the previous mesh geometry (correct material, wrong
    shape). A fresh path per table avoids that.
    """
    return f"/World/Asset_{idx:03d}"


def _cleanup_prev(stage: Usd.Stage, idx: int) -> None:
    """Drop the previous table's prim so the stage holds at most two at once."""
    prev = _asset_prim(idx - 1)
    if idx > 0 and stage.GetPrimAtPath(prev).IsValid():
        stage.RemovePrim(prev)


# scenesmith tables are glTF; USD cannot reference glTF directly, so they are
# converted to USD up front. Maps original glTF path -> converted USD path.
_GLTF_USD: dict[str, str] = {}


def preconvert_gltf(tables: list[TableAsset], cache_dir: Path) -> None:
    """Convert every glTF table to USD via the Isaac Lab MeshConverter."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    gltf_tables = [t for t in tables if t.kind == "gltf"]
    for i, table in enumerate(gltf_tables):
        print(f"[render_tables] convert glTF {i + 1}/{len(gltf_tables)}: {table.label}",
              flush=True)
        try:
            conv = MeshConverter(MeshConverterCfg(
                asset_path=table.asset_path,
                usd_dir=str(cache_dir),
                usd_file_name=f"{i:02d}_{table.category}.usd",
                force_usd_conversion=True,
                make_instanceable=False,
                # glTF is Y-up; rotate +90° about X so the table stands Z-up.
                rotation=(0.70710678, 0.70710678, 0.0, 0.0),
            ))
            _GLTF_USD[table.asset_path] = conv.usd_path
        except Exception as exc:  # noqa: BLE001 — record + skip, never abort
            print(f"[render_tables]   glTF convert FAILED: {exc}", flush=True)


def _apply_uniform_scale(stage: Usd.Stage, prim_path: str, scale: float) -> None:
    """Reset xform ops on ``prim_path`` to a clean uniform scale at the origin.

    Uses double precision: glTF assets converted by ``MeshConverter`` already
    carry a ``double3`` ``xformOp:scale``, and re-adding it as float would clash.
    """
    prim = stage.GetPrimAtPath(prim_path)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(scale, scale, scale))


def load_mesh_or_gltf(stage: Usd.Stage, table: TableAsset, idx: int) -> tuple[np.ndarray, float]:
    """Reference a standalone USD table, uniform-scaled to ``target-extent``.

    scenesmith ``gltf`` tables are looked up in the pre-converted USD cache.
    """
    path = table.asset_path
    if table.kind == "gltf":
        path = _GLTF_USD.get(table.asset_path, "")
        if not path:
            raise RuntimeError("glTF was not converted to USD")
    _cleanup_prev(stage, idx)
    prim_path = _asset_prim(idx)
    add_reference_to_stage(usd_path=_file_uri(path), prim_path=prim_path)
    for _ in range(8):  # glTF reference loading can be async
        simulation_app.update()

    lo, hi, _ = _bbox(stage, stage.GetPrimAtPath(prim_path))
    extent = _max_extent(lo, hi)
    scale = args.target_extent / extent if extent > 1e-6 else 1.0
    _apply_uniform_scale(stage, prim_path, scale)
    simulation_app.update()

    lo, hi, center = _bbox(stage, stage.GetPrimAtPath(prim_path))
    return center, _max_extent(lo, hi)


# -- internscenes-gen: isolate a table prim inside composed_scene.usd --


def _find_world_container(stage: Usd.Stage, scene_prim: str) -> Usd.Prim:
    """The container prim holding per-object children in a composed scene."""
    for sub in ("/root/world", "/world"):
        prim = stage.GetPrimAtPath(scene_prim + sub)
        if prim and prim.IsValid() and prim.GetChildren():
            return prim
    raise RuntimeError("internscenes world container not found under " + scene_prim)


def _find_table_prim(world: Usd.Prim, token: str, category: str) -> Usd.Prim | None:
    """Locate the table child prim by digit token + category token in its name."""
    by_token: dict[str, dict[str, Usd.Prim]] = {}
    for child in world.GetChildren():
        name = child.GetName()
        cat_m = _CHILD_CAT_RE.match(name)
        cat_tok = cat_m.group(2).lower() if cat_m else ""
        spawn_m = _SPAWN_TOKEN_RE.search(name)
        tail_m = _TAIL_DIGITS_RE.search(name)
        for tok in {m.group(1) for m in (spawn_m, tail_m) if m}:
            by_token.setdefault(tok, {})[cat_tok] = child
    cat_map = by_token.get(token, {})
    return cat_map.get(category) or next(iter(cat_map.values()), None)


def _isolate(world: Usd.Prim, target: Usd.Prim) -> None:
    """Deactivate every world child except the target's branch (full removal)."""
    tpath = target.GetPath().pathString
    for child in world.GetChildren():
        cpath = child.GetPath().pathString
        child.SetActive(tpath == cpath or tpath.startswith(cpath + "/"))


def load_internscene_table(stage: Usd.Stage, table: TableAsset, idx: int) -> tuple[np.ndarray, float]:
    """Load the composed scene, isolate + uniform-scale the table prim.

    The scene is reloaded fresh per table (cheap relative to rendering) so the
    active/visible state never carries over. Sibling prims are fully
    *deactivated* — not just hidden — so they neither render nor leak into the
    table's bounding box.
    """
    _cleanup_prev(stage, idx)
    scene_prim = _asset_prim(idx)
    add_reference_to_stage(usd_path=_file_uri(table.asset_path), prim_path=scene_prim)
    for _ in range(10):
        simulation_app.update()

    world = _find_world_container(stage, scene_prim)

    # ``spawn_asset(<digits>)`` model_uids carry the lookup token in the parens;
    # plain ``IM/.../<digits>`` model_uids carry it as the trailing number.
    spawn_m = re.search(r"spawn_asset\((\d+)\)", table.model_uid)
    tail_m = _TAIL_DIGITS_RE.search(table.model_uid)
    token = spawn_m.group(1) if spawn_m else (tail_m.group(1) if tail_m else "")
    target = _find_table_prim(world, token, table.category)
    if target is None:
        raise RuntimeError(f"table prim not found (token={token}, cat={table.category})")
    _isolate(world, target)
    simulation_app.update()

    lo, hi, _ = _bbox(stage, target)
    extent = _max_extent(lo, hi)
    scale = args.target_extent / extent if extent > 1e-6 else 1.0
    xf = UsdGeom.Xformable(target)
    op_name = "xformOp:scale:RenderScale"
    if op_name not in (xf.GetXformOpOrderAttr().Get() or []):
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble, opSuffix="RenderScale")
    target.GetAttribute(op_name).Set(Gf.Vec3d(scale, scale, scale))
    simulation_app.update()

    lo, hi, center = _bbox(stage, target)
    return center, _max_extent(lo, hi)


# --------------------------------------------------------------------------
# Render loop
# --------------------------------------------------------------------------

def capture(sim: SimulationContext, camera: Camera, center: np.ndarray,
            max_extent: float) -> np.ndarray:
    """Aim the camera at the table, let RTX converge, return an RGB uint8 array."""
    eye = _plan_camera(center, max_extent)
    camera.set_world_poses_from_view(
        eyes=torch.tensor([eye], dtype=torch.float32, device=sim.device),
        targets=torch.tensor([center], dtype=torch.float32, device=sim.device),
    )
    sim.step()
    for _ in range(args.render_warmup):
        sim.render()
    camera.update(sim.get_physics_dt())

    rgb = camera.data.output["rgb"][0, ..., :3]
    rgb = rgb.detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8) \
            if rgb.max() <= 1.0 else rgb.astype(np.uint8)
    return rgb


def main() -> int:
    out_dir = Path(args.out_dir)
    tile_dir = out_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    tables = discover_all_tables(Path(args.data_root))
    if args.limit > 0:
        tables = tables[: args.limit]
    print(f"[render_tables] {len(tables)} tables to render", flush=True)

    preconvert_gltf(tables, out_dir / "_gltf_usd_cache")

    sim, camera, stage = setup_scene()

    loaders = {
        "mesh": load_mesh_or_gltf,
        "gltf": load_mesh_or_gltf,
        "scene": load_internscene_table,
    }
    records: list[dict] = []
    for i, table in enumerate(tables):
        tile_name = f"{i:02d}_{table.dataset}_{table.category}.png"
        try:
            center, extent = loaders[table.kind](stage, table, i)
            rgb = capture(sim, camera, center, extent)
            Image.fromarray(rgb).save(tile_dir / tile_name)
            status = "ok"
            print(f"[render_tables] {i + 1}/{len(tables)} OK   {table.label} "
                  f"(extent={extent:.2f}m)", flush=True)
        except Exception as exc:  # noqa: BLE001 — log + skip, never abort the batch
            status = f"FAIL: {type(exc).__name__}: {exc}"
            print(f"[render_tables] {i + 1}/{len(tables)} FAIL {table.label} — {exc}",
                  flush=True)
        records.append({
            **table.to_dict(),
            "tile": f"tiles/{tile_name}",
            "status": status,
        })

    manifest = out_dir / "tables_manifest.json"
    manifest.write_text(json.dumps({
        "render_res": args.res,
        "target_extent": args.target_extent,
        "rendering_mode": "quality",
        "tables": records,
    }, indent=2), encoding="utf-8")
    n_ok = sum(r["status"] == "ok" for r in records)
    print(f"[render_tables] done — {n_ok}/{len(records)} ok — manifest: {manifest}",
          flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
