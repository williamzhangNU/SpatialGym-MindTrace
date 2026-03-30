# SpatialGym Assets

## Directory Structure

```
assets/
├── README.md
├── data/                    ← USDs, textures, manifests
│   ├── clevr_objects/       ← generated CLEVR multi-object USDs
│   └── random_shapes/       ← generated connected-block shape USDs
└── utils/                   ← generation scripts
    ├── generate_manifest.py
    ├── generate_clevr_object.py
    ├── generate_random_shapes.py
    └── voxelize_usd.py
```

## Manifest Format

Each asset group is described by a `manifest.json` co-located with the USD files under `data/<category>/manifest.json`.

```json
{
  "objects": [
    {"id": "block_01", "usd": "block_01.usd", "difficulty": 1},
    {"id": "block_02", "usd": "objects/block_02.usd"}
  ]
}
```

### Path resolution

`usd` values are **relative to the manifest file's parent directory**. `load_manifest()` resolves them to absolute paths.

### Fields

- `id` (required): Unique identifier within the group.
- `usd` (required): Relative path to the USD file.
- Any extra fields become `AssetEntry.meta` dict entries.

---

## Scene Presets

Background scenes (floor, walls, lights) are defined as Python config classes inheriting `StudioBoothSceneCfg`. No USD generation needed — just pick a preset in your task's SceneCfg.

| Preset class | Floor | Walls | Ceiling | Feel |
|:---|:---|:---|:---|:---|
| `StudioBoothSceneCfg` | mid-gray | mid-gray | yes | default neutral |
| `StudioBrightSceneCfg` | warm wood | off-white cream | yes | modern studio |
| `StudioDarkSceneCfg` | dark charcoal | dark gray | yes | cinematic |
| `GallerySceneCfg` | polished light gray | gallery white | yes | museum |
| `WorkshopSceneCfg` | concrete | brick brown | no ceiling | industrial |
| `MinimalSceneCfg` | mid-gray | none | none | open space |

**Usage in task SceneCfg:**

```python
from spatial_gym.figural.studio_scene import GallerySceneCfg

@configclass
class MyTaskSceneCfg(GallerySceneCfg):
    target_object = RigidObjectCfg(...)
```

All presets are in `source/spatial_gym_figural/spatial_gym/figural/studio_scene.py`.

---

## Asset Generation Scripts

All generation scripts are in `assets/utils/`. They use the standalone `pxr` (usd-core) package and do **not** require Isaac Lab / Omniverse.

```bash
pip install usd-core   # install in a separate env if using Omniverse
```

### generate_clevr_object.py — CLEVR Multi-Object Groups

Generates USD files containing multiple colored geometric objects (cubes, spheres, cylinders) grouped under `/Root`. Used by the **SceneMentalRotation** task as target objects.

```bash
# Generate 50 objects at difficulty 1 (3-4 sub-objects)
python assets/utils/generate_clevr_object.py \
    -o assets/data/clevr_objects -n 50 -d 1 --seed 42

# All difficulty levels with manifest
python assets/utils/generate_clevr_object.py \
    -o assets/data/clevr_objects -n 100 -d 1 2 3 --seed 42 --manifest
```

| Flag | Default | Description |
|:---|:---|:---|
| `-o` | (required) | Output directory |
| `-n` | 10 | Number of USDs to generate |
| `-d` | 1 2 3 | Difficulty: 1=3-4, 2=5-6, 3=7-8 objects |
| `--seed` | 42 | Random seed |
| `--manifest` | off | Write `manifest.json` (objects group) |

### generate_random_shapes.py — Connected-Block Shapes

Generates random shapes made of connected cubes with black wireframe edges, using frontier expansion (same algorithm as `Mental_Rotation/create_objects/random_shape.py`). Used by the **MentalRotation** task.

```bash
# Generate 50 shapes at difficulty 1 (4 blocks)
python assets/utils/generate_random_shapes.py \
    -o assets/data/random_shapes -n 50 -d 1 --seed 42

# All difficulties with manifest
python assets/utils/generate_random_shapes.py \
    -o assets/data/random_shapes -n 200 -d 1 2 3 --seed 0 --manifest

# Custom color, no wireframe
python assets/utils/generate_random_shapes.py \
    -o out -n 100 -d 2 --cube-size 0.3 --color 0.6 0.6 0.6 --no-edges --manifest
```

| Flag | Default | Description |
|:---|:---|:---|
| `-o` | (required) | Output directory |
| `-n` | 10 | Number of USDs to generate |
| `-d` | 1 2 3 | Difficulty: 1=4, 2=6, 3=8 blocks |
| `--seed` | 42 | Random seed |
| `--cube-size` | 0.4 | Cube side length |
| `--color R G B` | 0.0 0.78 1.0 | Cube color (cyan) |
| `--no-edges` | off | Skip black wireframe edges |
| `--manifest` | off | Write `manifest.json` (objects group) |

**Algorithm:** Frontier expansion from origin — grows in 6-connected directions, forming a connected 3D polyomino. Each cube gets 12 black wireframe edges.

### generate_manifest.py — Manifest Generator

Scans directories for `.usd` files and writes a `manifest.json`.

```bash
python assets/utils/generate_manifest.py assets/data/clevr_objects
python assets/utils/generate_manifest.py dir1 dir2 --output out/manifest.json
```

### voxelize_usd.py — Mesh-to-Voxel Converter

Converts mesh USD to PointInstancer voxel USD. Requires `usd-core`, `trimesh`, `numpy`.

```bash
python assets/utils/voxelize_usd.py --input in.usd --output out.usd --resolution 32
python assets/utils/voxelize_usd.py --input ./meshes --output ./voxels --workers 4
```

---

## End-to-End Workflows

### Mental Rotation (random shapes)

```bash
# 1. Generate random shape USDs
python assets/utils/generate_random_shapes.py \
    -o assets/data/random_shapes -n 100 -d 1 2 3 --seed 42 --manifest

# 2. Run task
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless \
    env.manifest=assets/data/random_shapes/manifest.json \
    env.num_variations=10 env.num_repeats=2
```

### Scene Mental Rotation (CLEVR objects)

```bash
# 1. Generate CLEVR object USDs
python assets/utils/generate_clevr_object.py \
    -o assets/data/clevr_objects -n 100 -d 1 2 3 --seed 42 --manifest

# 2. Run task
python scripts/evaluate.py --task SpatialGym-SceneMentalRotation-v0 --agent random --headless \
    env.manifest=assets/data/clevr_objects/manifest.json \
    env.num_variations=10 env.num_repeats=2
```

## Adding New Assets

1. Place USD files under `assets/data/<category>/`.
2. Generate `manifest.json`:
   ```bash
   python assets/utils/generate_manifest.py assets/data/my_assets
   ```
3. Pass to env: `env.manifest=assets/data/my_assets/manifest.json`
