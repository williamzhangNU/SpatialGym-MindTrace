# Camera Relocalization — Scene Preprocessing

Generates per-scene walkable grid and difficulty scores for the Camera Relocalization task.

## Output

For each scene directory, produces:

| File | Description |
|------|-------------|
| `walkable_cells.json` | Walkable grid, adjacency, obstacle height map, room cells |
| `difficulty_scores.json` | All valid (init, goal) pairs with D scores |
| `walkable_grid.png` | Grid visualization (room colors + door bridges) |

## Data Setup

Download the test subset (~12 GB) from HuggingFace into the framework data directory:

```bash
cd SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/
hf auth login          # one-time token login
hf download bibabooo/SpatialGym-Nav \
  --repo-type dataset \
  --local-dir . \
  --include "test_subset.tar.gz"
tar -xzf test_subset.tar.gz --strip-components=1 -C .
rm test_subset.tar.gz  # optional: free up space
```

The full 311 GB dataset (InteriorAgent / InternScenes / SceneSmith) can be downloaded
by omitting `--include` or by specifying a different `--include` pattern.

## Usage

```bash
# One-command preprocessing for all scenes (auto-detect dataset types)
./run_preprocess.sh /path/to/data

# With options
./run_preprocess.sh /path/to/data --scene-workers 8 --force

# Specific dataset type only
./run_preprocess.sh /path/to/data --dataset-type internscenes-gen
```

Requires `conda activate spatial_gym` (pxr needed for InteriorAgent obstacle extraction).

## Pipeline Steps

1. **Walkable grid** (`walkable_grid.py`) — extract room polygons + obstacles from scene data, compute 0.25m walkable grid with adjacency and obstacle heights
2. **Difficulty scores** (`precompute_difficulty.py`) — 3D ray casting FOV per state, N×N relevance matrix, capped BFS + coverage/relevance D score for all pairs
3. **Visualization** — walkable grid PNG with room colors and door bridges

## Supported Datasets

| Dataset | Room source | Obstacle source | Door detection |
|---------|------------|-----------------|----------------|
| InteriorAgent | `rooms.json` | USDA + pxr mesh bbox | USDA `door_NNNN` |
| InternScenes | `StructureMesh/boundary_points.json` | `layout.json` | N/A (single room) |
| SceneSmith | `room_geometry/*.sdf` + YAML | YAML + SDF/OBJ/GLTF | SDF wall gaps |

## Performance

Test subset (15 scenes): ~2 min with 4 workers.
Full dataset (353 scenes): ~1.7 hr sequential, ~25 min with 4 workers.
