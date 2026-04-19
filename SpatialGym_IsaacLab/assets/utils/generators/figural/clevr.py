"""CLEVR multi-object USD scene generator (perspective-taking / mental-rotation)."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from ..common import create_stage, write_manifest
from .primitives import COLORS, MATERIALS, SHAPES, place_objects, write_primitive

DIFFICULTY_OBJECTS: dict[int, tuple[int, int]] = {1: (3, 4), 2: (5, 6), 3: (7, 8)}

_R_MIN, _R_MAX = 0.15, 0.30   # object half-extent (uniform random per object)
_MIN_DIST = 0.20              # edge-to-edge XY gap between any two objects
_BOUND = 1.0                  # centres drawn from [-_BOUND, _BOUND]^2
_RETRIES = 80


@dataclass
class SceneObject:
    index: int
    shape: str
    material: str
    color: str
    radius: float
    position: tuple[float, float, float]   # bottom-centre (x, y, 0)


def _sample_specs(rng: random.Random, n: int) -> list[tuple[str, str, str, float]]:
    """Sample n per-object specs: (shape, material, color, radius)."""
    return [
        (rng.choice(SHAPES), rng.choice(list(MATERIALS)), rng.choice(list(COLORS)),
         rng.uniform(_R_MIN, _R_MAX))
        for _ in range(n)
    ]


def generate_scene(seed: int, difficulty: int) -> list[SceneObject]:
    """Sample and place objects for one CLEVR scene."""
    rng = random.Random(seed)
    lo, hi = DIFFICULTY_OBJECTS.get(difficulty, (3, 8))
    for _ in range(100):
        specs = _sample_specs(rng, rng.randint(lo, hi))
        positions = place_objects(
            rng, [r for *_, r in specs],
            bound=_BOUND, min_edge_gap=_MIN_DIST, retries=_RETRIES,
        )
        if positions is not None:
            return [SceneObject(i, s, m, c, r, (x, y, 0.0))
                    for i, ((s, m, c, r), (x, y)) in enumerate(zip(specs, positions))]
    raise RuntimeError(f"Cannot place objects (seed={seed}, difficulty={difficulty})")


def export_usd(objects: list[SceneObject], path: Path) -> None:
    """Export one CLEVR scene to a USD file (all objects rest with bottom on z=0)."""
    stage, root = create_stage(path)
    for obj in objects:
        roughness, metallic = MATERIALS[obj.material]
        write_primitive(
            stage, f"/Root/obj_{obj.index}",
            shape=obj.shape, color=COLORS[obj.color],
            roughness=roughness, metallic=metallic,
            half_ext=obj.radius, base_pos=obj.position,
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


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    entries: list[dict] = []
    for i in range(args.count):
        difficulty = rng.choice(args.difficulty)
        scene_seed = rng.randint(0, 2**31)
        objects = generate_scene(scene_seed, difficulty)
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
