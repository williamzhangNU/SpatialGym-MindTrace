"""Generate random connected-block shape USDs for mental rotation tasks.

Each USD contains a random shape made of connected cubes (with black wireframe
edges), grown via frontier expansion — the same algorithm as
Mental_Rotation/create_objects/random_shape.py, but exported as standalone USD
files instead of spawned at runtime.

Usage:
    # Generate 50 shapes at difficulty 1 (4 blocks)
    python assets/utils/generate_random_shapes.py --output assets/data/random_shapes \
        --count 50 --difficulty 1 --seed 42

    # Generate shapes at all difficulties with manifest
    python assets/utils/generate_random_shapes.py --output assets/data/random_shapes \
        --count 100 --difficulty 1 2 3 --seed 42 --manifest

    # Custom cube size and color
    python assets/utils/generate_random_shapes.py --output out --count 5 \
        --cube-size 0.4 --color 0.0 0.78 1.0 --difficulty 2
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# 6 adjacency directions on a 3D grid
DIRECTIONS: list[tuple[int, int, int]] = [
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
]

# Difficulty → number of blocks
DIFFICULTY_BLOCKS: dict[int, int] = {
    1: 4,
    2: 6,
    3: 8,
}

# Default cube color: cyan (matching original random_shape.py)
DEFAULT_COLOR: tuple[float, float, float] = (0.0, 0.78, 1.0)
BLACK: tuple[float, float, float] = (0.0, 0.0, 0.0)

# Edge thickness relative to cube size
EDGE_THICKNESS_RATIO: float = 0.02


# ---------------------------------------------------------------------------
# Block generation — frontier expansion (same algorithm as original)
# ---------------------------------------------------------------------------

def generate_block_positions(
    seed: int,
    difficulty: int | None = None,
    num_blocks_min: int = 4,
    num_blocks_max: int = 10,
) -> list[tuple[int, int, int]]:
    """Generate random connected block positions via frontier expansion.

    Starting from the origin, repeatedly pick a random frontier cell and grow
    in a random direction. All blocks share faces (6-connected).

    Args:
        seed: Random seed for reproducibility.
        difficulty: If set, overrides block count (1→4, 2→6, 3→8).
        num_blocks_min: Min blocks when difficulty is None.
        num_blocks_max: Max blocks when difficulty is None.

    Returns:
        List of (ix, iy, iz) grid positions.
    """
    rng = random.Random(seed)
    if difficulty is not None:
        n = DIFFICULTY_BLOCKS.get(difficulty, 6)
    else:
        n = rng.randint(num_blocks_min, num_blocks_max)

    occupied: set[tuple[int, int, int]] = {(0, 0, 0)}
    frontier: list[tuple[int, int, int]] = [(0, 0, 0)]

    while len(occupied) < n:
        if not frontier:
            break
        base = rng.choice(frontier)
        dx, dy, dz = rng.choice(DIRECTIONS)
        candidate = (base[0] + dx, base[1] + dy, base[2] + dz)
        if candidate in occupied:
            continue
        occupied.add(candidate)
        frontier.append(candidate)

    return list(occupied)


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def _create_material(
    stage: Usd.Stage, path: str,
    color: tuple[float, float, float],
    roughness: float = 0.65, metallic: float = 0.0,
) -> UsdShade.Material:
    """Create a UsdPreviewSurface material."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _add_edges(
    stage: Usd.Stage,
    parent_path: str,
    cube_index: int,
    local_center: Gf.Vec3d,
    cube_size: float,
    edge_material: UsdShade.Material,
) -> None:
    """Add 12 black wireframe edges around a cube (same as original _add_cube_black_edges)."""
    t = max(cube_size * EDGE_THICKNESS_RATIO, 0.005)
    s = cube_size

    j = 0
    for axis in range(3):
        # 4 edges along each axis
        scale = [t, t, t]
        scale[axis] = s
        for a in (-1, 1):
            for b in (-1, 1):
                offset = [0.0, 0.0, 0.0]
                offset[(axis + 1) % 3] = a * (s / 2)
                offset[(axis + 2) % 3] = b * (s / 2)

                edge_path = f"{parent_path}/edge_{cube_index}_{j}"
                edge = UsdGeom.Cube.Define(stage, edge_path)
                edge.GetSizeAttr().Set(1.0)
                pos = Gf.Vec3d(
                    local_center[0] + offset[0],
                    local_center[1] + offset[1],
                    local_center[2] + offset[2],
                )
                edge.AddTranslateOp().Set(pos)
                edge.AddScaleOp().Set(Gf.Vec3f(*scale))
                UsdShade.MaterialBindingAPI.Apply(edge.GetPrim()).Bind(edge_material)
                j += 1


def export_random_shape_usd(
    positions: list[tuple[int, int, int]],
    output_path: str | Path,
    cube_size: float = 0.4,
    color: tuple[float, float, float] = DEFAULT_COLOR,
    add_edges: bool = True,
) -> None:
    """Export a connected-block shape to USD.

    All cubes and edges are under /Root, centered at the centroid.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Root")

    # Compute centroid for centering
    cx = sum(p[0] for p in positions) / len(positions) * cube_size
    cy = sum(p[1] for p in positions) / len(positions) * cube_size
    cz = sum(p[2] for p in positions) / len(positions) * cube_size

    # Materials
    cube_mat = _create_material(stage, "/Root/CubeMaterial", color, roughness=0.65)
    edge_mat = _create_material(stage, "/Root/EdgeMaterial", BLACK, roughness=0.9) if add_edges else None

    for i, (ix, iy, iz) in enumerate(positions):
        # Local position relative to centroid
        lx = ix * cube_size - cx
        ly = iy * cube_size - cy
        lz = iz * cube_size - cz
        local_center = Gf.Vec3d(lx, ly, lz)

        cube_path = f"/Root/Cube_{i:02d}"
        cube = UsdGeom.Cube.Define(stage, cube_path)
        cube.GetSizeAttr().Set(cube_size)
        cube.AddTranslateOp().Set(local_center)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(cube_mat)

        if add_edges and edge_mat is not None:
            _add_edges(stage, "/Root", i, local_center, cube_size, edge_mat)

    root.GetPrim().SetCustomDataByKey("num_cubes", len(positions))
    root.GetPrim().SetCustomDataByKey("cube_size", cube_size)
    stage.SetDefaultPrim(root.GetPrim())
    stage.Save()


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------

def batch_generate(
    output_dir: Path,
    count: int,
    difficulties: list[int],
    seed: int,
    cube_size: float = 0.4,
    color: tuple[float, float, float] = DEFAULT_COLOR,
    add_edges: bool = True,
    write_manifest: bool = False,
) -> list[dict]:
    """Generate multiple random-shape USDs. Returns manifest entries."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    entries: list[dict] = []

    for i in range(count):
        difficulty = rng.choice(difficulties)
        shape_seed = rng.randint(0, 2**31)
        positions = generate_block_positions(shape_seed, difficulty=difficulty)

        filename = f"d{difficulty}_sample{i:04d}.usd"
        filepath = output_dir / filename
        export_random_shape_usd(positions, filepath, cube_size, color, add_edges)

        entries.append({
            "id": filepath.stem,
            "usd": filename,
            "difficulty": difficulty,
            "num_cubes": len(positions),
            "seed": shape_seed,
        })

    if write_manifest:
        manifest_path = output_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump({"objects": entries}, f, indent=2)
        print(f"Manifest: {manifest_path}")

    return entries


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate random connected-block shape USDs for mental rotation.",
    )
    parser.add_argument(
        "--output", "-o", type=Path, required=True,
        help="Output directory for generated USDs.",
    )
    parser.add_argument(
        "--count", "-n", type=int, default=10,
        help="Number of shapes to generate (default: 10).",
    )
    parser.add_argument(
        "--difficulty", "-d", type=int, nargs="+", default=[1, 2, 3],
        help="Difficulty levels (1=4 blocks, 2=6, 3=8). Default: 1 2 3.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--cube-size", type=float, default=0.4,
        help="Side length of each cube (default: 0.4).",
    )
    parser.add_argument(
        "--color", type=float, nargs=3, default=list(DEFAULT_COLOR),
        metavar=("R", "G", "B"),
        help="Cube color as floats 0-1 (default: 0.0 0.78 1.0 = cyan).",
    )
    parser.add_argument(
        "--no-edges", action="store_true",
        help="Skip black wireframe edges on cubes.",
    )
    parser.add_argument(
        "--manifest", action="store_true",
        help="Also generate manifest.json in the output directory.",
    )
    args = parser.parse_args()

    entries = batch_generate(
        output_dir=args.output.resolve(),
        count=args.count,
        difficulties=args.difficulty,
        seed=args.seed,
        cube_size=args.cube_size,
        color=tuple(args.color),
        add_edges=not args.no_edges,
        write_manifest=args.manifest,
    )
    print(f"Generated {len(entries)} shape USDs in {args.output.resolve()}")


if __name__ == "__main__":
    main()
