"""CLEVR multi-object USD scene generator (perspective-taking / mental-rotation)."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from ..common import create_stage, even_difficulties, with_retries, write_manifest
from .primitives import (
    COLORS, MATERIALS, SHAPES, place_objects, round_robin_sample, write_primitive, xy_bounding_radius,
)

DIFFICULTY_OBJECTS: dict[int, tuple[int, int]] = {1: (3, 4), 2: (5, 6), 3: (7, 8)}

_R_MIN, _R_MAX = 0.15, 0.30   # object XY half-extent (uniform random per object)
_MIN_DIST = 0.20              # edge-to-edge XY gap between any two objects
_BOUND = 1.20                 # centres drawn from [-_BOUND, _BOUND]^2 (fits within the 3.5 m camera orbit)
_RETRIES = 200


@dataclass
class SceneObject:
    index: int
    shape: str
    material: str
    color: str
    radius: float | tuple[float, float]  # XY half-extent; (hx, hy) for asymmetric cuboid
    half_h: float                        # Z half-extent
    rot_z: float                         # rotation around Z axis (degrees)
    position: tuple[float, float, float] # bottom-centre (x, y, 0)


_Spec = tuple[str, str, str, "float | tuple[float, float]", float, float]


def _sample_specs(rng: random.Random, n: int) -> list[_Spec]:
    """Sample n per-object specs: (shape, material, color, half_ext, half_h, rot_z).

    Shape/material/color are drawn round-robin so every scene shows multiple
    variants of each attribute (avoids all-rubber or all-sphere scenes at low
    difficulty). Cuboid draws independent (hx, hy) XY half-extents so it reads
    as rectangular; heights match XY half-extent so no object looks
    disproportionately tall.
    """
    shapes = round_robin_sample(rng, SHAPES, n)
    materials = round_robin_sample(rng, MATERIALS, n)
    colors = round_robin_sample(rng, COLORS, n)
    specs: list[_Spec] = []
    for shape, material, color in zip(shapes, materials, colors):
        if shape == "cuboid":
            half_ext = (rng.uniform(_R_MIN, _R_MAX), rng.uniform(_R_MIN, _R_MAX))
            half_h = rng.uniform(_R_MIN, _R_MAX)
        else:
            half_ext = rng.uniform(_R_MIN, _R_MAX)
            half_h = half_ext
        rot_z = rng.uniform(0.0, 360.0)
        specs.append((shape, material, color, half_ext, half_h, rot_z))
    return specs


def generate_scene(seed: int, difficulty: int) -> list[SceneObject] | None:
    """Sample and place objects for one CLEVR scene; ``None`` if placement fails."""
    rng = random.Random(seed)
    lo, hi = DIFFICULTY_OBJECTS.get(difficulty, (3, 8))
    specs = _sample_specs(rng, rng.randint(lo, hi))
    # Use circumscribed-circle radius so rotated cube/cuboid corners don't overlap.
    positions = place_objects(
        rng, [xy_bounding_radius(s, r) for s, _, _, r, _, _ in specs],
        bound=_BOUND, min_edge_gap=_MIN_DIST, retries=_RETRIES,
    )
    if positions is None:
        return None
    return [
        SceneObject(i, s, m, c, r, hh, rz, (x, y, 0.0))
        for i, ((s, m, c, r, hh, rz), (x, y)) in enumerate(zip(specs, positions))
    ]


def export_usd(objects: list[SceneObject], path: Path) -> None:
    """Export one CLEVR scene to a USD file (all objects rest with bottom on z=0)."""
    stage, root = create_stage(path)
    for obj in objects:
        roughness, metallic = MATERIALS[obj.material]
        write_primitive(
            stage, f"/Root/obj_{obj.index}",
            shape=obj.shape, color=COLORS[obj.color],
            roughness=roughness, metallic=metallic,
            half_ext=obj.radius, half_h=obj.half_h,
            base_pos=obj.position,
            rot_z=obj.rot_z,
        )
    root.GetPrim().SetCustomDataByKey("num_objects", len(objects))
    stage.Save()


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Output directory for generated USDs.")
    parser.add_argument("-n", "--count", type=int, default=10,
                        help="Number of scenes (default: 10).")
    parser.add_argument("-d", "--difficulty", type=int, nargs="+", default=[1, 2, 3],
                        help="Difficulty levels — 1:3-4 objects, 2:5-6, 3:7-8 (default: 1 2 3).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("--manifest", action="store_true",
                        help="Write manifest.json to the output directory.")


@with_retries(100)
def _attempt_scene(rng: random.Random, difficulty: int) -> tuple[int, list[SceneObject]] | None:
    """One scene attempt: ``(seed, objects)`` or ``None`` (decorator retries).

    Returns the *successful* seed so it can be recorded in the manifest for reproducibility.
    """
    seed = rng.randint(0, 2**31)
    objs = generate_scene(seed, difficulty)
    return (seed, objs) if objs is not None else None


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    entries: list[dict] = []
    for i, difficulty in enumerate(even_difficulties(args.difficulty, args.count)):
        scene_seed, objects = _attempt_scene(rng, difficulty)
        filename = f"d{difficulty}_sample{i:04d}.usd"
        export_usd(objects, out / filename)
        entries.append({
            "id": filename[:-4],
            "usd": filename,
            "difficulty": difficulty,
            "num_objects": len(objects),
            "seed": scene_seed,
        })
    if args.manifest:
        print(f"Manifest: {write_manifest(out, entries)}")
    print(f"Generated {len(entries)} CLEVR scenes → {out}")
