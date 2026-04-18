"""Random connected-block shape USD generator (mental-rotation)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from pxr import Gf, UsdGeom, UsdShade

from .common import bind_material, create_material, create_stage, write_manifest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DIRECTIONS: list[tuple[int, int, int]] = [
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
]
DIFFICULTY_BLOCKS: dict[int, int] = {1: 4, 2: 6, 3: 8}

DEFAULT_COLOR: tuple[float, float, float] = (0.0, 0.78, 1.0)  # cyan
BLACK: tuple[float, float, float] = (0.0, 0.0, 0.0)
_EDGE_RATIO = 0.02


# ---------------------------------------------------------------------------
# Block generation — frontier expansion
# ---------------------------------------------------------------------------

def generate_positions(seed: int, difficulty: int) -> list[tuple[int, int, int]]:
    """Generate connected block grid positions via frontier expansion."""
    rng = random.Random(seed)
    n = DIFFICULTY_BLOCKS.get(difficulty, 6)
    occupied: set[tuple[int, int, int]] = {(0, 0, 0)}
    frontier: list[tuple[int, int, int]] = [(0, 0, 0)]
    while len(occupied) < n and frontier:
        base = rng.choice(frontier)
        dx, dy, dz = rng.choice(DIRECTIONS)
        cand = (base[0] + dx, base[1] + dy, base[2] + dz)
        if cand not in occupied:
            occupied.add(cand)
            frontier.append(cand)
    return list(occupied)


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def _add_edges(
    stage: object,
    cube_index: int,
    center: Gf.Vec3d,
    size: float,
    mat: UsdShade.Material,
) -> None:
    """Add 12 black wireframe edge cuboids around one cube."""
    t = max(size * _EDGE_RATIO, 0.005)
    j = 0
    for axis in range(3):
        scale = [t, t, t]
        scale[axis] = size
        for a in (-1, 1):
            for b in (-1, 1):
                offset = [0.0, 0.0, 0.0]
                offset[(axis + 1) % 3] = a * (size / 2)
                offset[(axis + 2) % 3] = b * (size / 2)
                edge = UsdGeom.Cube.Define(stage, f"/Root/edge_{cube_index}_{j}")
                edge.GetSizeAttr().Set(1.0)
                edge.AddTranslateOp().Set(Gf.Vec3d(center[0] + offset[0], center[1] + offset[1], center[2] + offset[2]))
                edge.AddScaleOp().Set(Gf.Vec3f(*scale))
                bind_material(edge.GetPrim(), mat)
                j += 1


def export_usd(
    positions: list[tuple[int, int, int]],
    path: Path,
    cube_size: float = 0.4,
    color: tuple[float, float, float] = DEFAULT_COLOR,
    edges: bool = True,
) -> None:
    """Export a connected-block shape to USD, centred at the block centroid."""
    stage, root = create_stage(path)
    cx = sum(p[0] for p in positions) / len(positions) * cube_size
    cy = sum(p[1] for p in positions) / len(positions) * cube_size
    cz = sum(p[2] for p in positions) / len(positions) * cube_size

    cube_mat = create_material(stage, "/Root/CubeMat", color, roughness=0.65)
    edge_mat = create_material(stage, "/Root/EdgeMat", BLACK, roughness=0.90) if edges else None

    for i, (ix, iy, iz) in enumerate(positions):
        center = Gf.Vec3d(ix * cube_size - cx, iy * cube_size - cy, iz * cube_size - cz)
        cube = UsdGeom.Cube.Define(stage, f"/Root/Cube_{i:02d}")
        cube.GetSizeAttr().Set(cube_size)
        cube.AddTranslateOp().Set(center)
        bind_material(cube.GetPrim(), cube_mat)
        if edges and edge_mat is not None:
            _add_edges(stage, i, center, cube_size, edge_mat)

    root.GetPrim().SetCustomDataByKey("num_cubes", len(positions))
    root.GetPrim().SetCustomDataByKey("cube_size", cube_size)
    stage.Save()


# ---------------------------------------------------------------------------
# CLI interface
# ---------------------------------------------------------------------------

def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Output directory for generated USDs.")
    parser.add_argument("-n", "--count", type=int, default=10,
                        help="Number of shapes (default: 10).")
    parser.add_argument("-d", "--difficulty", type=int, nargs="+", default=[1, 2, 3],
                        help="Difficulty levels — 1:4 blocks, 2:6, 3:8 (default: 1 2 3).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("--cube-size", type=float, default=0.4,
                        help="Side length of each cube in metres (default: 0.4).")
    parser.add_argument("--color", type=float, nargs=3, default=list(DEFAULT_COLOR),
                        metavar=("R", "G", "B"),
                        help="Cube RGB colour 0-1 (default: 0.0 0.78 1.0 = cyan).")
    parser.add_argument("--no-edges", action="store_true",
                        help="Omit black wireframe edges.")
    parser.add_argument("--manifest", action="store_true",
                        help="Write manifest.json to the output directory.")


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    entries: list[dict] = []
    for i in range(args.count):
        difficulty = rng.choice(args.difficulty)
        shape_seed = rng.randint(0, 2**31)
        positions = generate_positions(shape_seed, difficulty)
        filename = f"d{difficulty}_sample{i:04d}.usd"
        export_usd(positions, out / filename, args.cube_size, tuple(args.color), not args.no_edges)  # type: ignore[arg-type]
        entries.append({
            "id": filename[:-4],
            "usd": filename,
            "difficulty": difficulty,
            "num_cubes": len(positions),
            "seed": shape_seed,
        })
    if args.manifest:
        print(f"Manifest: {write_manifest(out, entries)}")
    print(f"Generated {len(entries)} shapes → {out}")
