# Camera Relocalization — Scene Preprocessing

Offline preprocessing pipeline for the Camera Relocalization task.
Must be run once per dataset before launching the environment.

## Full Pipeline (run in order)

### 1. Download data

```bash
cd SpatialGym_IsaacLab/assets/environmental/camera_relocalization/
hf auth login          # one-time token login
hf download bibabooo/SpatialGym-Nav \
  --repo-type dataset \
  --local-dir . \
  --include "test_subset.tar.gz"
tar -xzf test_subset.tar.gz --strip-components=1 -C .
rm test_subset.tar.gz  # optional: free up space
```

The full 311 GB dataset (InteriorAgent / InternScenes / SceneSmith) can be downloaded
by omitting `--include`.

### 2. Bake lighting into USDs (non-InteriorAgent scenes only)

InteriorAgent scenes have built-in lights. InternScenes and SceneSmith scenes need
lights added once, in-place, before use with Isaac Lab's RTX renderer.

```bash
conda activate spatial_gym
cd SpatialGym_IsaacLab/assets/utils/camera_relocalization/

# Dry-run first to see what will be added
python bake_scene_lighting.py --data-dir /path/to/test_subset --dry-run

# Bake all non-InteriorAgent scenes
python bake_scene_lighting.py --data-dir /path/to/test_subset
```

Lighting values per dataset (exact same as former runtime `_setup_lighting()`):

| Dataset | Lights added |
|---------|-------------|
| InteriorAgent | skipped (has built-in lights) |
| InternScenes-Gen | DomeLight (intensity=2.0, exposure=10.0, white) + DistantLight (intensity=2.5, exposure=11.0, rotateXYZ=(25,0,160)) |
| SceneSmith | DomeLight (intensity=1.3, exposure=9.5, peach) + SphereLight point (intensity=100000, at (4,1,6)) |

This step is **idempotent** — safe to re-run.

### 3. Compute walkable grids and difficulty scores

```bash
# All scenes (auto-detect dataset types)
./run_preprocess.sh /path/to/test_subset

# With options
./run_preprocess.sh /path/to/test_subset --scene-workers 8 --force
./run_preprocess.sh /path/to/test_subset --dataset-type internscenes-gen
```

Requires `conda activate spatial_gym` (pxr needed for InteriorAgent obstacle extraction).

Output per scene:

| File | Description |
|------|-------------|
| `walkable_cells.json` | Walkable grid, adjacency |
| `difficulty_scores.json` | All valid (init, goal) pairs with D scores |
| `walkable_grid.png` | Grid visualization |

### 4. Generate manifest

The manifest is a single JSON file that the environment reads at startup to discover
scenes, filter by difficulty, and locate per-scene data files.

```bash
python generate_camera_reloc_manifest.py \
    --data-dir /path/to/test_subset \
    -o /path/to/manifest.json

# Minimum pair counts per difficulty (optional quality filter)
python generate_camera_reloc_manifest.py \
    --data-dir /path/to/test_subset \
    -o /path/to/manifest.json \
    --min-d1 100 --min-d2 50 --min-d3 10
```

Manifest entry format:
```json
{
  "id": "kujiale_0003",
  "usd": "test_subset/interioragent/kujiale_0003/kujiale_0003.usda",
  "dataset_type": "interioragent",
  "walkable_cells": "/abs/path/to/walkable_cells.json",
  "difficulty_scores": "/abs/path/to/difficulty_scores.json",
  "d1_count": 10908,
  "d2_count": 11447,
  "d3_count": 31701
}
```

The `usd` path is relative to the manifest file; `walkable_cells` / `difficulty_scores`
are absolute. Re-generate the manifest if you move the data directory.

### 5. Upload preprocessed data (optional)

After preprocessing, re-upload baked USDs + JSON files to HuggingFace so other
users skip steps 2–3:

```bash
hf upload bibabooo/SpatialGym-Nav \
  --repo-type dataset \
  /path/to/test_subset test_subset/
```

## Runtime Usage

Pass the manifest path via Hydra config override:

```bash
/home/user/isaacsim/python.sh SpatialGym_IsaacLab/scripts/evaluate.py \
  --task SpatialGym-CameraReloc-v0 \
  --agent random \
  --headless \
  env.manifest=/path/to/manifest.json \
  env.difficulty=1 \
  env.num_variations=4
```

## Supported Datasets

| Dataset | Room source | Obstacle source | Door detection |
|---------|------------|-----------------|----------------|
| InteriorAgent | `rooms.json` | USDA + pxr mesh bbox | USDA `door_NNNN` |
| InternScenes | `StructureMesh/boundary_points.json` | `layout.json` | N/A (single room) |
| SceneSmith | `room_geometry/*.sdf` + YAML | YAML + SDF/OBJ/GLTF | SDF wall gaps |

## Performance

Test subset (15 scenes): ~2 min preprocessing with 4 workers.
Full dataset (353 scenes): ~1.7 hr sequential, ~25 min with 4 workers.
