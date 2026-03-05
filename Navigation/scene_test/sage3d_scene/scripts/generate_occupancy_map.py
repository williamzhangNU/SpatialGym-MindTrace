"""
Generate 2D occupancy map from SAGE-3D collision USD using Isaac Sim occupancy map extension.

Uses isaacsim.asset.gen.omap to sample collision geometry at a given height and output
a PNG image (occupied=black, free=white, unseen=gray). Bounds can be read from
occupancy.json in the scene folder if present, or from structure.json room profiles.
"""

import argparse
import json
import os
import sys

from isaacsim import SimulationApp

parser = argparse.ArgumentParser(
    description="Generate occupancy map from SAGE-3D collision USD via Isaac Sim"
)
parser.add_argument(
    "--scene_dir",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/SAGE-3D/0001_839920",
    help="SAGE-3D scene folder containing *_collision.usd and optionally occupancy.json / structure.json",
)
parser.add_argument(
    "--collision_usd",
    type=str,
    default=None,
    help="Path to collision USD file. If not set, first *_collision.usd in scene_dir is used.",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default=None,
    help="Directory for output PNG. Default: same as script location (scene_test/sage3d_scene).",
)
parser.add_argument(
    "--height",
    type=float,
    default=0.5,
    help="Height (m) for 2D occupancy slice. Default: 0.5",
)
parser.add_argument(
    "--cell_size",
    type=float,
    default=0.05,
    help="Cell size in meters. Default: 0.05",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run without GUI.",
)
parser.add_argument(
    "--wall_thickness",
    type=float,
    default=0.15,
    help="Wall thickness in meters for structure fallback rasterization. Default: 0.15",
)
args = parser.parse_args()

simulation_app = SimulationApp({"headless": args.headless})

# Ensure occupancy map extension is loadable (isaacsim is already from simulation_app; omap path is not in PYTHONPATH)
import types
_isaac_root = os.environ.get("ISAAC_PATH", "/home/user/isaacsim")
_omap_ext = os.path.join(_isaac_root, "exts", "isaacsim.asset.gen.omap")
if _omap_ext not in sys.path:
    sys.path.insert(0, _omap_ext)

# Attach isaacsim.asset.gen.omap to the already-loaded isaacsim namespace so "from isaacsim.asset.gen.omap.bindings import _omap" works
def _ensure_omap_extension():
    import isaacsim
    omap_omap_dir = os.path.join(_omap_ext, "isaacsim", "asset", "gen", "omap")
    if not os.path.isdir(omap_omap_dir):
        return False
    if not hasattr(isaacsim, "asset"):
        m = types.ModuleType("isaacsim.asset")
        m.__path__ = [os.path.join(_omap_ext, "isaacsim", "asset")]
        sys.modules["isaacsim.asset"] = m
        isaacsim.asset = m
    if not hasattr(isaacsim.asset, "gen"):
        m = types.ModuleType("isaacsim.asset.gen")
        m.__path__ = [os.path.join(_omap_ext, "isaacsim", "asset", "gen")]
        sys.modules["isaacsim.asset.gen"] = m
        isaacsim.asset.gen = m
    if not hasattr(isaacsim.asset.gen, "omap"):
        m = types.ModuleType("isaacsim.asset.gen.omap")
        m.__path__ = [omap_omap_dir]
        sys.modules["isaacsim.asset.gen.omap"] = m
        isaacsim.asset.gen.omap = m
    return True

if not _ensure_omap_extension():
    print("ERROR: Occupancy map extension dir not found:", _omap_ext)
    simulation_app.close()
    sys.exit(1)

import numpy as np
from PIL import Image

import omni.physx
import omni.usd
try:
    from isaacsim.asset.gen.omap.bindings import _omap
except ModuleNotFoundError as e:
    try:
        from omni.isaac.occupancy_map.bindings import _occupancy_map as _omap
    except ModuleNotFoundError:
        print("ERROR: Could not import occupancy map:", e)
        print("Extension path used:", _omap_ext)
        simulation_app.close()
        sys.exit(1)
from isaacsim.core.utils.stage import open_stage
from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics


def _point_in_polygon(px: float, py: float, vertices: list) -> bool:
    """Ray-casting point-in-polygon (vertices as list of [x,y])."""
    n = len(vertices)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(vertices[i][0]), float(vertices[i][1])
        xj, yj = float(vertices[j][0]), float(vertices[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _rasterize_line(
    out: np.ndarray,
    x_min: float, y_min: float, cell_size: float,
    x0: float, y0: float, x1: float, y1: float,
    half_width_cells: int,
) -> None:
    """Mark cells along line segment (x0,y0)-(x1,y1) and within half_width_cells as occupied (0)."""
    ny, nx = out.shape
    # Sample along segment with step ~ cell_size so we don't miss cells
    steps = max(2, int(np.hypot(x1 - x0, y1 - y0) / cell_size) + 1)
    for k in range(steps + 1):
        t = k / steps
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        ci = int(round((x - x_min) / cell_size - 0.5))
        cj = int(round((y - y_min) / cell_size - 0.5))
        for di in range(-half_width_cells, half_width_cells + 1):
            for dj in range(-half_width_cells, half_width_cells + 1):
                i, j = ci + di, cj + dj
                if 0 <= i < nx and 0 <= j < ny:
                    out[j, i] = 0


def _rasterize_objects_from_labels(
    out: np.ndarray,
    labels_path: str,
    x_min: float, y_min: float, cell_size: float,
    height: float,
    height_margin: float = 0.5,
) -> None:
    """Mark 2D footprints of objects from labels.json (bounding_box) as occupied (0). Only objects whose bbox z overlaps [height - margin, height + margin] are drawn."""
    if not os.path.isfile(labels_path):
        return
    with open(labels_path, "r") as f:
        objects = json.load(f)
    if not isinstance(objects, list):
        return
    ny, nx = out.shape
    z_lo, z_hi = height - height_margin, height + height_margin
    for obj in objects:
        bbox = obj.get("bounding_box")
        if not bbox or len(bbox) < 8:
            continue
        xs = [float(p["x"]) for p in bbox]
        ys = [float(p["y"]) for p in bbox]
        zs = [float(p["z"]) for p in bbox]
        if min(zs) > z_hi or max(zs) < z_lo:
            continue
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        i0 = max(0, int((x0 - x_min) / cell_size))
        i1 = min(nx, int((x1 - x_min) / cell_size) + 1)
        j0 = max(0, int((y0 - y_min) / cell_size))
        j1 = min(ny, int((y1 - y_min) / cell_size) + 1)
        out[j0:j1, i0:i1] = 0


def _rasterize_occupancy_from_structure(
    structure_path: str,
    x_min: float, y_min: float, x_max: float, y_max: float,
    nx: int, ny: int, cell_size: float,
    wall_thickness_m: float = 0.15,
    labels_path: str = None,
    height: float = 0.5,
) -> np.ndarray:
    """Rasterize room profiles + objects: walls and outside = occupied (0), room interior = free (255), then objects from labels.json = occupied (0)."""
    out = np.zeros((ny, nx), dtype=np.uint8)
    if not os.path.isfile(structure_path):
        out[:] = 128  # unknown
        return out
    with open(structure_path, "r") as f:
        data = json.load(f)
    rooms = data.get("rooms", [])
    if not rooms:
        out[:] = 128
        return out
    half_width_cells = max(1, int(round(0.5 * wall_thickness_m / cell_size)))
    # 1) Draw all room boundary edges as occupied (walls)
    for room in rooms:
        profile = room.get("profile", [])
        if len(profile) < 3:
            continue
        for idx in range(len(profile)):
            x0, y0 = float(profile[idx][0]), float(profile[idx][1])
            x1, y1 = float(profile[(idx + 1) % len(profile)][0]), float(profile[(idx + 1) % len(profile)][1])
            _rasterize_line(out, x_min, y_min, cell_size, x0, y0, x1, y1, half_width_cells)
    # 2) Fill interior of each room as free
    for j in range(ny):
        for i in range(nx):
            cx = x_min + (i + 0.5) * cell_size
            cy = y_min + (j + 0.5) * cell_size
            for room in rooms:
                profile = room.get("profile", [])
                if len(profile) >= 3 and _point_in_polygon(cx, cy, profile):
                    out[j, i] = 255
                    break
    # 3) Rasterize objects from labels.json as occupied (furniture, doors, etc.)
    if labels_path:
        _rasterize_objects_from_labels(out, labels_path, x_min, y_min, cell_size, height)
    return out


# -----------------------------------------------------------------------------
# Resolve paths (use collision USD only for occupancy generation)
# -----------------------------------------------------------------------------
scene_dir = os.path.abspath(args.scene_dir)
if args.collision_usd:
    stage_path = os.path.abspath(args.collision_usd)
else:
    stage_path = None
    for name in sorted(os.listdir(scene_dir)):
        if name.endswith("_collision.usd"):
            stage_path = os.path.join(scene_dir, name)
            break
    if not stage_path or not os.path.isfile(stage_path):
        print("ERROR: No *_collision.usd found in scene_dir and --collision_usd not set.")
        simulation_app.close()
        sys.exit(1)
collision_path = stage_path

if args.output_dir:
    output_dir = os.path.abspath(args.output_dir)
else:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.abspath(os.path.join(script_dir, ".."))

os.makedirs(output_dir, exist_ok=True)
scene_name = os.path.basename(scene_dir)
output_path = os.path.join(output_dir, f"{scene_name}_occupancy.png")

# -----------------------------------------------------------------------------
# Load bounds from occupancy.json or structure.json
# -----------------------------------------------------------------------------
occupancy_json = os.path.join(scene_dir, "occupancy.json")
structure_json = os.path.join(scene_dir, "structure.json")
x_min, y_min = -10.0, -10.0
x_max, y_max = 10.0, 10.0

if os.path.isfile(occupancy_json):
    with open(occupancy_json, "r") as f:
        occ = json.load(f)
    if "min" in occ and len(occ["min"]) >= 2:
        x_min, y_min = float(occ["min"][0]), float(occ["min"][1])
    if "max" in occ and len(occ["max"]) >= 2:
        x_max, y_max = float(occ["max"][0]), float(occ["max"][1])
    if "scale" in occ and args.cell_size == 0.05:
        args.cell_size = float(occ["scale"])
elif os.path.isfile(structure_json):
    with open(structure_json, "r") as f:
        data = json.load(f)
    all_x, all_y = [], []
    for room in data.get("rooms", []):
        for edge in room.get("profile", []):
            if len(edge) >= 2:
                all_x.append(float(edge[0]))
                all_y.append(float(edge[1]))
    if all_x and all_y:
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        # small margin
        margin = 0.5
        x_min -= margin
        y_min -= margin
        x_max += margin
        y_max += margin

height = args.height
half_z = 0.05
origin = (0.0, 0.0, 0.0)
min_bound = (x_min, y_min, height - half_z)
max_bound = (x_max, y_max, height + half_z)

print("=" * 60)
print("SAGE-3D Occupancy Map Generation")
print("=" * 60)
print(f"Stage (collision USD): {collision_path}")
print(f"Bounds: X=[{x_min}, {x_max}], Y=[{y_min}, {y_max}], height={height}m")
print(f"Cell size: {args.cell_size}m")
print(f"Output: {output_path}")

# -----------------------------------------------------------------------------
# Load stage and generate map
# -----------------------------------------------------------------------------
if not open_stage(stage_path):
    print("ERROR: Failed to open stage:", stage_path)
    simulation_app.close()
    sys.exit(1)

# Allow stage to load
for _ in range(10):
    simulation_app.update()

stage = omni.usd.get_context().get_stage()

# SAGE-3D collision USD often has mesh geometry but no UsdPhysics.CollisionAPI; PhysX only sees prims with CollisionAPI. Apply it to all Meshes so the occupancy generator can see them.
mesh_count = 0
collision_added = 0
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Mesh):
        mesh_count += 1
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(prim)
            collision_added += 1
if collision_added > 0:
    print(f"Applied CollisionAPI to {collision_added} mesh prims (PhysX requires this for occupancy).")
if mesh_count == 0:
    print("WARNING: No Mesh prims found in collision USD; occupancy generator may return empty.")

# Ensure a physics scene exists so PhysX picks up collision (required for occupancy map)
physics_scene_path = "/World/physicsScene"
if not stage.GetPrimAtPath(physics_scene_path):
    UsdPhysics.Scene.Define(stage, Sdf.Path(physics_scene_path))
    physx_scene_api = PhysxSchema.PhysxSceneAPI.Get(stage, physics_scene_path)
    if physx_scene_api:
        physx_scene_api.CreateEnableCCDAttr(True)
        physx_scene_api.CreateEnableStabilizationAttr(True)
        physx_scene_api.CreateEnableGPUDynamicsAttr(False)
        physx_scene_api.CreateBroadphaseTypeAttr("MBP")
        physx_scene_api.CreateSolverTypeAttr("TGS")
for _ in range(30):
    simulation_app.update()

# PhysX needs timeline play to register collision for the occupancy generator
timeline = omni.timeline.get_timeline_interface()
timeline.play()
for _ in range(60):
    simulation_app.update()
timeline.stop()
for _ in range(10):
    simulation_app.update()

physx = omni.physx.acquire_physx_interface()
stage_id = omni.usd.get_context().get_stage_id()
generator = _omap.Generator(physx, stage_id)

# Cell values: 4=occupied, 5=free, 6=unseen (doc convention)
generator.update_settings(args.cell_size, 4.0, 5.0, 6.0)
generator.set_transform(origin, min_bound, max_bound)
generator.generate2d()

buffer = generator.get_buffer()
dims = generator.get_dimensions()
# dims is (nx, ny, nz); for 2d, nz=1. Buffer is row-major.
nx, ny = int(dims[0]), int(dims[1])

if nx <= 0 or ny <= 0:
    print("WARNING: Generator returned zero dimensions; falling back to structure.json room rasterization.")
    # Fallback: rasterize room profiles from structure.json (free=inside room, occupied=outside)
    nx = max(1, int(round((x_max - x_min) / args.cell_size)))
    ny = max(1, int(round((y_max - y_min) / args.cell_size)))
    labels_json = os.path.join(scene_dir, "labels.json")
    out = _rasterize_occupancy_from_structure(
        structure_json, x_min, y_min, x_max, y_max, nx, ny, args.cell_size,
        wall_thickness_m=args.wall_thickness,
        labels_path=labels_json,
        height=height,
    )
else:
    arr = np.array(buffer, dtype=np.float64).reshape((ny, nx))
    # 4 -> 0 (black), 5 -> 255 (white), 6 -> 128 (gray)
    out = np.zeros_like(arr, dtype=np.uint8)
    out[arr == 4] = 0
    out[arr == 5] = 255
    out[arr == 6] = 128

img = Image.fromarray(out, mode="L")
img.save(output_path)
print(f"Saved occupancy map: {output_path} ({nx}x{ny})")

simulation_app.close()
