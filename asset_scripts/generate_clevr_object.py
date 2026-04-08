"""Generate CLEVR-style multi-object USDs for scene-level mental rotation.

Each USD contains multiple colored geometric objects (cubes, spheres, cylinders)
grouped under a single /Root Xform. No ground, lights, or camera — those come
from the env's scene config (or a separate scene USD).

Usage:
    # Generate 50 objects at difficulty 1 (3-4 objects)
    python assets/utils/generate_clevr_object.py --output assets/data/clevr_objects \
        --count 50 --difficulty 1 --seed 42

    # Generate objects at all difficulties
    python assets/utils/generate_clevr_object.py --output assets/data/clevr_objects \
        --count 20 --difficulty 1 2 3 --seed 42

    # Generate and also create manifest.json
    python assets/utils/generate_clevr_object.py --output assets/data/clevr_objects \
        --count 30 --difficulty 2 --seed 0 --manifest
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


# ---------------------------------------------------------------------------
# High-poly cylinder mesh via trimesh (matches Isaac Lab's MeshCylinderCfg)
# ---------------------------------------------------------------------------

def _define_trimesh_geom(
    stage: Usd.Stage, prim_path: str,
    tm: trimesh.Trimesh,
    position: tuple[float, float, float],
) -> UsdGeom.Mesh:
    """Write a trimesh object as UsdGeom.Mesh (matches Isaac Lab's mesh spawner)."""
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*v) for v in tm.vertices.tolist()]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(tm.faces.flatten().tolist()))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(tm.faces)))
    mesh.GetSubdivisionSchemeAttr().Set("bilinear")
    mesh.AddTranslateOp().Set(Gf.Vec3d(*position))
    return mesh


# ---------------------------------------------------------------------------
# CLEVR vocabulary (mirrors clevr_spatial/constants.py)
# ---------------------------------------------------------------------------

SHAPES: list[str] = ["cube", "sphere", "cylinder"]

SIZE_TO_RADIUS: dict[str, float] = {"small": 0.18, "large": 0.28}

MATERIALS: list[str] = ["rubber", "metal"]

COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "red":    (0.85, 0.20, 0.20),
    "blue":   (0.20, 0.30, 0.90),
    "green":  (0.20, 0.80, 0.30),
    "purple": (0.60, 0.25, 0.85),
    "cyan":   (0.20, 0.85, 0.85),
    "yellow": (0.90, 0.85, 0.15),
    "orange": (0.95, 0.55, 0.15),
    "pink":   (0.95, 0.45, 0.65),
}
COLOR_NAMES: list[str] = list(COLORS_RGB.keys())

MATERIAL_PROPS: dict[str, tuple[float, float]] = {
    "metal":  (0.35, 1.0),
    "rubber": (0.85, 0.0),
}

# Difficulty → (min_objects, max_objects)
DIFFICULTY_OBJECTS: dict[int, tuple[int, int]] = {
    1: (3, 4),
    2: (5, 6),
    3: (7, 8),
}

# Placement
MIN_DIST: float = 0.20
PLACEMENT_BOUND: float = 1.0
MAX_RETRIES: int = 80


# ---------------------------------------------------------------------------
# Object data
# ---------------------------------------------------------------------------

@dataclass
class SceneObject:
    """Single CLEVR object for USD export."""

    index: int
    shape: str
    size: str
    material: str
    color: str
    radius: float
    position: tuple[float, float, float]  # (x, y, z) world center


# ---------------------------------------------------------------------------
# Scene generation (pure logic)
# ---------------------------------------------------------------------------

def _sample_and_place(
    rng: random.Random, num_objects: int,
) -> list[SceneObject] | None:
    """Sample objects with random attributes and place with collision avoidance."""
    objects: list[SceneObject] = []
    placed: list[tuple[float, float, float]] = []  # (x, y, radius)

    for i in range(num_objects):
        size = rng.choice(list(SIZE_TO_RADIUS.keys()))
        r = SIZE_TO_RADIUS[size]
        shape = rng.choice(SHAPES)
        material = rng.choice(MATERIALS)
        color = rng.choice(COLOR_NAMES)

        success = False
        for _ in range(MAX_RETRIES):
            x = rng.uniform(-PLACEMENT_BOUND, PLACEMENT_BOUND)
            y = rng.uniform(-PLACEMENT_BOUND, PLACEMENT_BOUND)
            valid = True
            for px, py, pr in placed:
                dist = math.sqrt((x - px) ** 2 + (y - py) ** 2)
                if dist - r - pr < MIN_DIST:
                    valid = False
                    break
            if valid:
                placed.append((x, y, r))
                z = r  # bottom on z=0
                objects.append(SceneObject(i, shape, size, material, color, r, (x, y, z)))
                success = True
                break
        if not success:
            return None
    return objects


def generate_scene(seed: int, difficulty: int) -> list[SceneObject]:
    """Generate one CLEVR scene with placed objects."""
    rng = random.Random(seed)
    lo, hi = DIFFICULTY_OBJECTS.get(difficulty, (3, 8))
    num_objects = rng.randint(lo, hi)

    for _ in range(100):
        result = _sample_and_place(rng, num_objects)
        if result is not None:
            return result
    raise RuntimeError(f"Failed to place {num_objects} objects after 100 attempts (seed={seed})")


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def _create_material(
    stage: Usd.Stage, path: str,
    color: tuple[float, float, float],
    roughness: float, metallic: float,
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


def export_scene_usd(
    objects: list[SceneObject], output_path: str | Path,
) -> None:
    """Export a CLEVR scene to USD. All objects under /Root Xform."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Root")

    for obj in objects:
        prim_path = f"/Root/obj_{obj.index}"
        color = COLORS_RGB[obj.color]
        roughness, metallic = MATERIAL_PROPS[obj.material]
        r = obj.radius

        # Create geometry
        if obj.shape == "cube":
            geom = UsdGeom.Cube.Define(stage, prim_path)
            geom.GetSizeAttr().Set(2.0 * r)
            geom.AddTranslateOp().Set(Gf.Vec3d(*obj.position))
        elif obj.shape == "sphere":
            tm = trimesh.creation.uv_sphere(radius=r, count=[64, 64])
            geom = _define_trimesh_geom(stage, prim_path, tm, obj.position)
        elif obj.shape == "cylinder":
            tm = trimesh.creation.cylinder(radius=r, height=2.0 * r, sections=128)
            geom = _define_trimesh_geom(stage, prim_path, tm, obj.position)
        else:
            geom = UsdGeom.Cube.Define(stage, prim_path)
            geom.GetSizeAttr().Set(2.0 * r)
            geom.AddTranslateOp().Set(Gf.Vec3d(*obj.position))

        # Material
        mat_path = f"{prim_path}/Material"
        material = _create_material(stage, mat_path, color, roughness, metallic)
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(material)

    # Metadata
    root.GetPrim().SetCustomDataByKey("num_objects", len(objects))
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
    write_manifest: bool = False,
) -> list[dict]:
    """Generate multiple CLEVR object USDs. Returns manifest entries."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    entries: list[dict] = []

    for i in range(count):
        difficulty = rng.choice(difficulties)
        scene_seed = rng.randint(0, 2**31)
        objects = generate_scene(scene_seed, difficulty)

        filename = f"d{difficulty}_sample{i:04d}.usd"
        filepath = output_dir / filename
        export_scene_usd(objects, filepath)

        entries.append({
            "id": filepath.stem,
            "usd": filename,
            "difficulty": difficulty,
            "num_objects": len(objects),
            "seed": scene_seed,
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
        description="Generate CLEVR-style multi-object USDs.",
    )
    parser.add_argument(
        "--output", "-o", type=Path, required=True,
        help="Output directory for generated USDs.",
    )
    parser.add_argument(
        "--count", "-n", type=int, default=10,
        help="Number of scenes to generate (default: 10).",
    )
    parser.add_argument(
        "--difficulty", "-d", type=int, nargs="+", default=[1, 2, 3],
        help="Difficulty levels to sample from (1=3-4 objects, 2=5-6, 3=7-8). Default: 1 2 3.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42).",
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
        write_manifest=args.manifest,
    )
    print(f"Generated {len(entries)} CLEVR object USDs in {args.output.resolve()}")


if __name__ == "__main__":
    main()
