# Camera Relocalization — Scene Preprocessing

Offline pipeline that turns raw 3rd-party scene data into walkable grids,
difficulty-scored (init, goal) pairs, and a runtime manifest. Run once per
dataset before launching the env. Not registered as an asset generator (no USDs
emitted) — invoke directly.

> Requires a conda env with `usd-core` (pxr); **must not** be the Isaac Sim env.
> See [`../../README.md`](../../README.md).

## Pipeline

### 1. Download data

Fetch via [`assets/download.sh`](../../../README.md#download-pre-built-assets) —
the HuggingFace dataset already ships preprocessed JSONs per scene, so step 2
is only needed when regenerating from raw geometry.

```bash
bash SpatialGym_IsaacLab/assets/download.sh camera_relocalization          # test_subset (~ MB)
bash SpatialGym_IsaacLab/assets/download.sh camera_relocalization --full   # full 311 GB
```

The data lands under `assets/data/environmental/camera_relocalization/`
(InteriorAgent + InternScenes + SceneSmith). May require
`huggingface-cli login` once if the repo is gated.

### 2. Preprocess + manifest

```bash
cd SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/
./run_preprocess.sh /path/to/test_subset                                   # all scenes
./run_preprocess.sh /path/to/test_subset --scene-workers 8 --force         # parallel, force
./run_preprocess.sh /path/to/test_subset --dataset-type internscenes-gen   # one dataset only
```

`run_preprocess.sh` does per-scene preprocessing **and** writes four runtime
manifests to `<data-dir>/`: `manifest.json` (all datasets) plus one per
dataset (`manifest_{interioragent,internscenes-gen,scenesmith}.json`).
Runs cannot mix datasets at runtime (shared `/World/` lights would
contaminate neighbours), so benchmark entry points use the per-dataset
manifests.

To re-run only the manifest step with stricter filters:

```bash
python generate_camera_reloc_manifest.py --data-dir /path/to/test_subset \
    -o /path/to/manifest.json --min-d1 100 --min-d2 50 --min-d3 10
```

## Outputs (per scene)

#### `walkable_cells.json` — discrete navigation graph

| Field | Meaning |
|---|---|
| `step` | Grid step in metres. |
| `cells` | `[[ix, iy], …]` walkable cell indices. |
| `room_ids` | `{"ix,iy": [room_id, …]}` rooms each cell belongs to. |
| `adjacency` | `{"ix,iy": [a_+x, a_+y, a_-x, a_-y]}` — 0/1 same-room neighbour mask. |
| `components` | Connected components, as lists of cell-list indices. |
| `height_map` | `{"ix,iy": z}` floor height (m). |
| `room_cells` | Cells assigned to a labelled room (subset of `cells`). |

#### `difficulty_scores.json` — sampleable `(init, goal)` pairs

| Field | Meaning |
|---|---|
| `config` | FOV / grid params used during scoring. |
| `stats` | Per-scene FOV / omni-vis percentile stats (for threshold tuning). |
| `pairs[i].init`, `.goal` | `[ix, iy, yaw]` start / goal state. |
| `pairs[i].d` | Difficulty score (`len × (1 − w_cov) × (1 − w_rel)`). |
| `pairs[i].len` | BFS path length in grid steps. |
| `pairs[i].turns` | Yaw-change count along the BFS path. |
| `pairs[i].tier` | Difficulty tier `1`/`2`/`3` after joint (D, len) filter (see ``constants.py::DIFFICULTY_CONSTRAINTS``). Pairs matching no tier are dropped from the output. |

#### `visibility.json` — pairwise weighted-FOV overlap

Enables O(1) weighted-FOV-IOU at runtime:
`iou(i, j) = overlap[i,j] / (W_sums[i] + W_sums[j] − overlap[i,j])`.

| Field | Meaning |
|---|---|
| `config` | FOV / grid params (mirrors `difficulty_scores.json`). |
| `n_states` | Number of `(ix, iy, yaw)` states (= `len(states)`). |
| `states` | `[[ix, iy, yaw], …]` in index order. |
| `W_sums` | Per-state total visible-cell weight, length `n_states`. |
| `overlap` | `{"i,j": v}` sparse upper-triangle (`i < j`); zeros below threshold dropped. |

#### `walkable_grid.png`

Top-down grid visualisation — debugging only, not consumed by the env.

### Runtime manifest entry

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

`usd` is relative to the manifest; `walkable_cells` / `difficulty_scores` /
`visibility` are absolute (regenerate the manifest if data moves).
`visibility` is optional — entries without it still load, but the `fov_iou`
metric is reported as 0 for those scenes.

## Runtime usage

Activate the Isaac Lab env (the one set up by `setup_isaac.sh`) and point
`env.manifest` at a single-dataset manifest:

```bash
python SpatialGym_IsaacLab/scripts/evaluate.py \
  --task SpatialGym-CameraRelocalization-v0 --agent random --headless \
  env.manifest=SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/test_subset/manifest_interioragent.json \
  env.difficulty=1 env.num_variations=4
```

Swap the manifest filename to `manifest_internscenes-gen.json` or
`manifest_scenesmith.json` for the other datasets — never mix them in one run.

## Supported datasets

| Dataset | Room source | Obstacle source | Door detection |
|---|---|---|---|
| InteriorAgent | `rooms.json` | USDA + pxr mesh bbox | USDA `door_NNNN` |
| InternScenes  | `StructureMesh/boundary_points.json` | `layout.json` | N/A (single room) |
| SceneSmith    | `room_geometry/*.sdf` + YAML | YAML + SDF/OBJ/GLTF | SDF wall gaps |

## Performance

Test subset (15 scenes): ~2 min with 4 workers.
Full dataset (353 scenes): ~1.7 hr sequential, ~25 min with 4 workers.

## Uploading preprocessed data (optional)

Push scene dirs back to HuggingFace so other users skip step 2:

```bash
hf upload bibabooo/SpatialGym-Nav --repo-type dataset \
  SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/test_subset \
  test_subset/
```
