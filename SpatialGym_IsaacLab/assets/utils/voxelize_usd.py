"""Offline USD voxelizer: convert mesh USD to PointInstancer voxel USD.

Auto-detects single file vs directory for batch mode.

Usage:
    python voxelize_usd.py --input in.usd --output out.usd --resolution 32
    python voxelize_usd.py --input ./select_objects --output ./voxel --workers 4 --count 10

Dependencies: pxr (usd-core), trimesh, numpy. tqdm for batch mode.
Install usd-core (pxr) in a separate env — it conflicts with Isaac Lab / Omniverse's bundled pxr.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


# ---------------------------------------------------------------------------
# Mesh extraction
# ---------------------------------------------------------------------------

def _extract_meshes(stage: Usd.Stage) -> list[trimesh.Trimesh]:
    """Extract all UsdGeom.Mesh prims as trimesh objects in world space."""
    meshes: list[trimesh.Trimesh] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh_schema = UsdGeom.Mesh(prim)

        points = np.array(mesh_schema.GetPointsAttr().Get(), dtype=np.float64)
        face_vertex_indices = np.array(mesh_schema.GetFaceVertexIndicesAttr().Get())
        face_vertex_counts = np.array(mesh_schema.GetFaceVertexCountsAttr().Get())

        # Fan-triangulate quads/n-gons (trimesh only accepts triangles)
        faces: list[list[int]] = []
        idx = 0
        for count in face_vertex_counts:
            if count == 3:
                faces.append(face_vertex_indices[idx : idx + 3].tolist())
            elif count == 4:
                v = face_vertex_indices[idx : idx + 4]
                faces.append([v[0], v[1], v[2]])
                faces.append([v[0], v[2], v[3]])
            else:
                for i in range(1, count - 1):
                    faces.append([
                        face_vertex_indices[idx],
                        face_vertex_indices[idx + i],
                        face_vertex_indices[idx + i + 1],
                    ])
            idx += count

        # Bake world transform into vertices
        xformable = UsdGeom.Xformable(prim)
        world_xform = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        xform_mat = np.array(world_xform, dtype=np.float64)
        points_h = np.hstack([points, np.ones((len(points), 1))])
        points = (points_h @ xform_mat)[:, :3]

        meshes.append(trimesh.Trimesh(vertices=points, faces=faces, process=False))
    return meshes


def _convert_y_up_to_z_up(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotate mesh from Y-up to Z-up: (x, y, z) -> (x, -z, y)."""
    v = mesh.vertices
    mesh.vertices = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])
    return mesh


# ---------------------------------------------------------------------------
# Voxelization
# ---------------------------------------------------------------------------

def voxelize_mesh(
    mesh: trimesh.Trimesh,
    resolution: int = 32,
    fill: bool = True,
) -> tuple[np.ndarray, float]:
    """Voxelize a mesh and return normalized, centered voxel centers + cube size.

    Returns:
        centers: (N, 3) array of voxel centers in [-0.5, 0.5] range.
        cube_size: side length of each cube after normalization.
    """
    mesh_max_dim = mesh.bounding_box.extents.max()
    voxel_size = mesh_max_dim / resolution

    voxel_grid = mesh.voxelized(pitch=voxel_size)
    if fill:
        voxel_grid = voxel_grid.fill()

    centers = voxel_grid.points

    # Normalize: center at origin, scale so max dimension fits in [-0.5, 0.5]
    bbox_center = (centers.min(axis=0) + centers.max(axis=0)) / 2.0
    max_dim = (centers.max(axis=0) - centers.min(axis=0)).max() + voxel_size
    centers = (centers - bbox_center) / max_dim
    cube_size = float(voxel_size / max_dim)

    return centers, cube_size


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def _create_default_material(
    stage: Usd.Stage,
    path: str,
    diffuse_color: tuple[float, float, float] = (0.7, 0.7, 0.7),
    roughness: float = 0.65,
    metallic: float = 0.0,
) -> UsdShade.Material:
    """Create a UsdPreviewSurface material and return it."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*diffuse_color),
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(
        shader.ConnectableAPI(), "surface",
    )
    return material


def export_point_instancer(
    output_path: str,
    centers: np.ndarray,
    cube_size: float,
    diffuse_color: tuple[float, float, float] = (0.7, 0.7, 0.7),
) -> None:
    """Write a PointInstancer USD with cube instances at the given centers."""
    n = len(centers)
    stage = Usd.Stage.CreateNew(output_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Root")
    instancer = UsdGeom.PointInstancer.Define(stage, "/Root/VoxelInstancer")

    # Prototypes: [0] visible cube, [1] null (empty mesh, renders nothing)
    UsdGeom.Scope.Define(stage, "/Root/VoxelInstancer/Prototypes")
    cube = UsdGeom.Cube.Define(stage, "/Root/VoxelInstancer/Prototypes/Cube")
    cube.GetSizeAttr().Set(cube_size)

    material = _create_default_material(
        stage, "/Root/VoxelInstancer/Prototypes/Material",
        diffuse_color=diffuse_color,
    )
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(material)

    # Null prototype — empty mesh, used to hide instances via protoIndices swap
    UsdGeom.Mesh.Define(stage, "/Root/VoxelInstancer/Prototypes/NullProto")

    instancer.GetProtoIndicesAttr().Set(Vt.IntArray([0] * n))
    instancer.GetPositionsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in centers]))
    instancer.GetPrototypesRel().SetTargets([
        "/Root/VoxelInstancer/Prototypes/Cube",
        "/Root/VoxelInstancer/Prototypes/NullProto",
    ])

    root.GetPrim().SetCustomDataByKey("num_voxels", n)
    root.GetPrim().SetCustomDataByKey("cube_size", cube_size)

    stage.SetDefaultPrim(root.GetPrim())
    stage.Save()


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------

def voxelize_usd_file(
    input_path: str | Path,
    output_path: str | Path,
    resolution: int = 32,
    fill: bool = True,
    diffuse_color: tuple[float, float, float] = (0.7, 0.7, 0.7),
) -> int:
    """Voxelize a single USD mesh file end-to-end.

    Returns:
        Number of voxels generated.

    Raises:
        FileNotFoundError: If input_path does not exist.
        RuntimeError: If no meshes are found in the USD.
    """
    input_path = Path(input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input USD not found: {input_path}")

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.Open(str(input_path))
    up_axis = UsdGeom.GetStageUpAxis(stage)
    meshes = _extract_meshes(stage)
    if not meshes:
        raise RuntimeError(f"No UsdGeom.Mesh prims found in {input_path}")

    combined = trimesh.util.concatenate(meshes)
    if up_axis == UsdGeom.Tokens.y:
        combined = _convert_y_up_to_z_up(combined)

    centers, cube_size = voxelize_mesh(combined, resolution=resolution, fill=fill)
    export_point_instancer(str(output_path), centers, cube_size, diffuse_color=diffuse_color)
    return len(centers)


# ---------------------------------------------------------------------------
# Batch API
# ---------------------------------------------------------------------------

@dataclass
class _BatchTask:
    """Single file task for multiprocessing pool."""
    input_path: Path
    output_path: Path
    resolution: int
    fill: bool
    diffuse_color: tuple[float, float, float]


def _process_one(task: _BatchTask) -> str:
    """Worker function: voxelize one file, return status string."""
    try:
        n = voxelize_usd_file(
            task.input_path, task.output_path, task.resolution, task.fill,
            diffuse_color=task.diffuse_color,
        )
        return f"OK ({n} voxels): {task.input_path.name}"
    except RuntimeError:
        return f"SKIP (no meshes): {task.input_path.name}"
    except Exception as e:
        return f"FAIL ({e}): {task.input_path.name}"


def batch_voxelize(
    input_dir: Path,
    output_dir: Path,
    resolution: int = 32,
    fill: bool = True,
    count: int | None = None,
    seed: int | None = None,
    workers: int = 1,
    diffuse_color: tuple[float, float, float] = (0.7, 0.7, 0.7),
) -> None:
    """Voxelize USD files in a directory with multiprocessing.

    Args:
        input_dir: Directory containing source USD files.
        output_dir: Directory for voxelized output.
        resolution: Voxel grid resolution.
        fill: Solid fill if True, surface-only if False.
        count: Process only this many files (randomly sampled). None = all.
        seed: Random seed for file sampling.
        workers: Number of parallel worker processes.
    """
    from tqdm import tqdm

    usd_files = sorted(input_dir.glob("*.usd"))
    if not usd_files:
        raise FileNotFoundError(f"No USD files found in {input_dir}")

    if count is not None and count < len(usd_files):
        usd_files = random.Random(seed).sample(usd_files, count)

    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [_BatchTask(f, output_dir / f.name, resolution, fill, diffuse_color) for f in usd_files]

    print(f"Voxelizing {len(tasks)} files (workers={workers}, res={resolution}, fill={fill})")

    with Pool(processes=workers) as pool:
        for status in tqdm(pool.imap_unordered(_process_one, tasks), total=len(tasks), desc="Voxelizing", unit="file"):
            tqdm.write(status)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Voxelize USD mesh assets into PointInstancer USDs.")
    parser.add_argument("--input", type=str, required=True, help="Input USD file or directory.")
    parser.add_argument("--output", type=str, required=True, help="Output USD file or directory.")
    parser.add_argument("--resolution", type=int, default=32, help="Voxel grid resolution (default: 32).")
    parser.add_argument("--fill", dest="fill", action="store_true", default=True, help="Solid fill (default).")
    parser.add_argument("--no-fill", dest="fill", action="store_false", help="Surface-only voxels.")
    parser.add_argument("--color", type=float, nargs=3, default=[0.7, 0.7, 0.7], metavar=("R", "G", "B"), help="Diffuse color for voxel material (default: 0.7 0.7 0.7).")
    parser.add_argument("--count", type=int, default=None, help="Batch: number of files to process (default: all).")
    parser.add_argument("--seed", type=int, default=None, help="Batch: random seed for file selection.")
    parser.add_argument("--workers", type=int, default=max(1, cpu_count() // 2), help="Batch: parallel workers (default: half CPU count).")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()

    if input_path.is_file():
        n = voxelize_usd_file(input_path, args.output, args.resolution, args.fill, diffuse_color=tuple(args.color))
        print(f"Saved {n} voxels -> {Path(args.output).resolve()}")
    elif input_path.is_dir():
        batch_voxelize(
            input_dir=input_path,
            output_dir=Path(args.output).resolve(),
            resolution=args.resolution,
            fill=args.fill,
            count=args.count,
            seed=args.seed,
            workers=args.workers,
            diffuse_color=tuple(args.color),
        )
    else:
        raise FileNotFoundError(f"Input not found: {input_path}")


if __name__ == "__main__":
    main()
