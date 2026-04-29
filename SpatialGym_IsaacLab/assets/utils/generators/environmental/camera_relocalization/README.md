# Camera Relocalization — Scene Preprocessing

Offline preprocessing pipeline for the Camera Relocalization task.
Must be run once per dataset before launching the environment.

These scripts are **not** registered as asset generators (they produce
walkable grids and scores, not USDs) — invoke them directly.

## Pipeline

### 1. Download data

Per the project convention (see [`assets/README.md`](../../../README.md)),
scene data lives under `assets/data/environmental/camera_relocalization/`.
The HF dataset ships with preprocessed `walkable_cells.json` +
`difficulty_scores.json` per scene, so step 2 below is only needed when
regenerating from raw geometry.

```bash
mkdir -p SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/
cd SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/
hf auth login          # one-time token login
hf download bibabooo/SpatialGym-Nav \
  --repo-type dataset \
  --local-dir . \
  --include "test_subset.tar.gz"
tar -xzf test_subset.tar.gz --strip-components=1 -C .
rm test_subset.tar.gz  # optional
```

Omit `--include` to fetch the full 311 GB dataset (InteriorAgent +
InternScenes + SceneSmith). Large data is git-ignored under `assets/data/`.

### 2. Preprocess + manifest (end-to-end)

```bash
cd SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/

./run_preprocess.sh /path/to/test_subset                                   # all scenes
./run_preprocess.sh /path/to/test_subset --scene-workers 8 --force         # parallel, force
./run_preprocess.sh /path/to/test_subset --dataset-type internscenes-gen   # one dataset only
```

`run_preprocess.sh` does both the per-scene preprocessing **and** writes
the runtime manifests to `<data-dir>/`. Four manifests are emitted:
`manifest.json` (all datasets) plus `manifest_{interioragent,internscenes-gen,scenesmith}.json`
(single-dataset). Runs cannot mix datasets at runtime (shared `/World/` lights
would contaminate neighbours), so benchmark entry points typically use the
per-dataset manifests.

Requires a conda env with `usd-core` (pxr) — InteriorAgent obstacle
extraction imports `pxr`. Do **not** run inside the Isaac Sim env; see
[`../../README.md`](../../README.md) for the env separation rule.

Output per scene:

| File | Description |
|------|-------------|
| `walkable_cells.json` | Walkable grid, room IDs, adjacency, height map |
| `difficulty_scores.json` | All valid (init, goal) pairs with D scores |
| `visibility.json` | Pairwise weighted-FOV overlap (enables the `fov_iou` metric) |
| `walkable_grid.png` | Grid visualization |

#### Re-generating the manifest with filters (optional)

To keep only scenes with at least N pairs per difficulty, re-run the
manifest generator directly:

```bash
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
  "visibility": "/abs/path/to/visibility.json",
  "difficulty_counts": {"d1": 10908, "d2": 11447, "d3": 31701}
}
```

The `visibility` field is optional — entries without it still load, but the
`fov_iou` metric will be reported as 0 for those scenes.

`usd` is relative to the manifest file; `walkable_cells` and
`difficulty_scores` are absolute. Re-generate the manifest if the data
directory moves.

## Runtime usage

Activate the Isaac Lab conda env (the one set up by `setup_isaac.sh`, not
`spatial_gym`), then point `env.manifest` at the single-dataset manifest
you want to evaluate on:

```bash
python SpatialGym_IsaacLab/scripts/evaluate.py \
  --task SpatialGym-CameraRelocalization-v0 \
  --agent random \
  --headless \
  env.manifest=SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/test_subset/manifest_interioragent.json \
  env.difficulty=1 \
  env.num_variations=4
```

Swap the manifest filename to `manifest_internscenes-gen.json` or
`manifest_scenesmith.json` for the other datasets — never mix them in one run.

## Supported datasets

| Dataset | Room source | Obstacle source | Door detection |
|---------|-------------|-----------------|----------------|
| InteriorAgent | `rooms.json` | USDA + pxr mesh bbox | USDA `door_NNNN` |
| InternScenes  | `StructureMesh/boundary_points.json` | `layout.json` | N/A (single room) |
| SceneSmith    | `room_geometry/*.sdf` + YAML | YAML + SDF/OBJ/GLTF | SDF wall gaps |

## Performance

Test subset (15 scenes): ~2 min with 4 workers.
Full dataset (353 scenes): ~1.7 hr sequential, ~25 min with 4 workers.

## Uploading preprocessed data (optional)

After a successful run you can push the scene dirs back to HuggingFace so
other users skip step 2:

```bash
hf upload bibabooo/SpatialGym-Nav \
  --repo-type dataset \
  SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/test_subset \
  test_subset/
```
