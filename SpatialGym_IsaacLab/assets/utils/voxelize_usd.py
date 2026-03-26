"""Offline USD voxelizer: convert mesh USD to PointInstancer voxel USD.

Extracts all UsdGeom.Mesh prims from an input USD, voxelizes them via trimesh,
normalizes + centers the result, and exports a PointInstancer USD with cube
instances. The output USD is compatible with Isaac Lab's MultiUsdFileCfg spawner.

Usage:
    python assets/utils/voxelize_usd.py \
        --input /path/to/input.usd \
        --output /path/to/output.usd \
        --resolution 32 \
        --fill              # solid fill (default)
        --no-fill           # surface only

Dependencies: pxr (usd-core), trimesh, numpy. No AppLauncher needed.
Install usd-core in a separate env — it conflicts with Isaac Lab / Omniverse's bundled pxr.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, Vt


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

        # Read topology
        points = np.array(mesh_schema.GetPointsAttr().Get(), dtype=np.float64)
        face_vertex_indices = np.array(mesh_schema.GetFaceVertexIndicesAttr().Get())
        face_vertex_counts = np.array(mesh_schema.GetFaceVertexCountsAttr().Get())

        # Build faces — trimesh only accepts triangles, so we fan-triangulate quads/n-gons
        faces: list[list[int]] = []
        idx = 0
        for count in face_vertex_counts:
            if count == 3:
                faces.append(face_vertex_indices[idx : idx + 3].tolist())
            elif count == 4:
                # Simple fan triangulation for quads
                v = face_vertex_indices[idx : idx + 4]
                faces.append([v[0], v[1], v[2]])
                faces.append([v[0], v[2], v[3]])
            else:
                # General fan triangulation for n-gons
                for i in range(1, count - 1):
                    faces.append([
                        face_vertex_indices[idx],
                        face_vertex_indices[idx + i],
                        face_vertex_indices[idx + i + 1],
                    ])
            idx += count

        # Bake world transform into vertices — USD stores vertices in local coords,
        # but parent Xforms may have translate/rotate/scale that we need to apply
        xformable = UsdGeom.Xformable(prim)
        world_xform = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        xform_mat = np.array(world_xform, dtype=np.float64).T  # USD row-major → numpy col-major
        points_h = np.hstack([points, np.ones((len(points), 1))])  # homogeneous coords for 4x4 multiply
        points = (points_h @ xform_mat)[:, :3]

        meshes.append(trimesh.Trimesh(vertices=points, faces=faces, process=False))
    return meshes


def _convert_y_up_to_z_up(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotate mesh from Y-up to Z-up: (x, y, z) → (x, -z, y).

    This is a +90° rotation around the X-axis, which maps Y-up to Z-up while
    preserving handedness and avoiding any apparent rotation around Z.
    """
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
    # Determine voxel pitch from mesh extent
    mesh_max_dim = mesh.bounding_box.extents.max()
    voxel_size = mesh_max_dim / resolution

    voxel_grid = mesh.voxelized(pitch=voxel_size)
    if fill:
        voxel_grid = voxel_grid.fill()

    centers = voxel_grid.points  # (N, 3) world-space centers

    # Normalize: center at origin, scale so max dimension fits in [-0.5, 0.5].
    # +voxel_size compensates for half-voxel overshoot at edges.
    bbox_center = (centers.min(axis=0) + centers.max(axis=0)) / 2.0
    max_dim = (centers.max(axis=0) - centers.min(axis=0)).max() + voxel_size
    centers = (centers - bbox_center) / max_dim
    cube_size = float(voxel_size / max_dim)

    return centers, cube_size


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def export_point_instancer(
    output_path: str,
    centers: np.ndarray,
    cube_size: float,
) -> None:
    """Write a PointInstancer USD with cube instances at the given centers.

    Always exports as Z-up (Isaac Lab / Isaac Sim default). Y-up sources must
    be rotated before voxelization, not handled here.
    """
    n = len(centers)
    stage = Usd.Stage.CreateNew(output_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Root Xform container — Isaac Lab spawner uses this as defaultPrim to apply
    # runtime translate/scale; identity transform here, offsets baked into voxel coords
    root = UsdGeom.Xform.Define(stage, "/Root")

    # PointInstancer with a single Cube prototype
    instancer = UsdGeom.PointInstancer.Define(stage, "/Root/VoxelInstancer")
    cube = UsdGeom.Cube.Define(stage, "/Root/VoxelInstancer/Prototypes/Cube")
    cube.GetSizeAttr().Set(cube_size)

    instancer.GetProtoIndicesAttr().Set(Vt.IntArray([0] * n))
    instancer.GetPositionsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in centers]))
    instancer.GetPrototypesRel().SetTargets(["/Root/VoxelInstancer/Prototypes/Cube"])

    # Metadata for runtime use
    root.GetPrim().SetCustomDataByKey("num_voxels", n)
    root.GetPrim().SetCustomDataByKey("cube_size", cube_size)

    stage.SetDefaultPrim(root.GetPrim())
    stage.Save()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Voxelize a USD mesh asset into a PointInstancer USD.")
    parser.add_argument("--input", type=str, required=True, help="Input USD file path.")
    parser.add_argument("--output", type=str, required=True, help="Output USD file path.")
    parser.add_argument("--resolution", type=int, default=32, help="Voxel grid resolution (default: 32).")
    parser.add_argument("--fill", dest="fill", action="store_true", default=True, help="Solid fill (default).")
    parser.add_argument("--no-fill", dest="fill", action="store_false", help="Surface-only voxels.")
    args = parser.parse_args()

    # Validate input
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input USD not found: {input_path}")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract meshes from USD
    stage = Usd.Stage.Open(str(input_path))
    up_axis = UsdGeom.GetStageUpAxis(stage)
    meshes = _extract_meshes(stage)
    if not meshes:
        raise RuntimeError(f"No UsdGeom.Mesh prims found in {input_path}")

    # Step 2: Merge meshes and convert to Z-up if needed
    combined = trimesh.util.concatenate(meshes)
    print(f"Meshes: {len(meshes)}, Vertices: {len(combined.vertices)}, Source up: {up_axis}")
    if up_axis == UsdGeom.Tokens.y:
        combined = _convert_y_up_to_z_up(combined)
        print("Converted Y-up → Z-up")

    # Step 3: Voxelize, normalize, center
    centers, cube_size = voxelize_mesh(combined, resolution=args.resolution, fill=args.fill)
    print(f"Voxels: {len(centers)}, Cube size: {cube_size:.6f}")
    print(f"Bbox min: {centers.min(axis=0)}")
    print(f"Bbox max: {centers.max(axis=0)}")

    # Step 4: Export PointInstancer USD (always Z-up)
    export_point_instancer(str(output_path), centers, cube_size)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
