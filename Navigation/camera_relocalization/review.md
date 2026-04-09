# Camera Relocalization — Review Checklist

This document provides a complete picture of the Camera Relocalization task implementation for code review. It covers what we built, what requirements must be met, where files live, and what to verify.

---

## 1. Task Overview

**Camera Relocalization** is an environmental-scale spatial reasoning task in SpatialGym. A VLM agent is placed in a 3D indoor scene and must navigate from an **init** viewpoint to match a **goal** viewpoint using discrete actions (`move_forward`, `turn_left`, `turn_right`, `turnaround`, `submit`).

The agent sees:
- **Turn 1:** goal image + current image (first-person RGB renders from IsaacSim)
- **Turn 2+:** current image only

Success: agent calls `submit` at the exact goal position AND yaw.

---

## 2. File Inventory

### Framework files (PR target: `spatial_gym_environmental/camera_relocalization/`)

| File | Description |
|------|-------------|
| `__init__.py` | `gym.register("SpatialGym-CameraReloc-v0", ...)` |
| `camera_relocalization_env.py` | `CameraRelocEnv(BaseSpatialEnv)` + `CameraRelocVLMEnv(BaseVLMEnv)` |
| `camera_relocalization_env_cfg.py` | `CameraRelocSceneCfg`, `CameraRelocEnvCfg`, `CameraRelocVLMEnvCfg` |
| `camera_relocalization_metrics.py` | `CameraRelocMetrics(BaseTaskMetrics)` |

### Preprocessing tools (PR target: `assets/utils/camera_relocalization/`)

| File | Description |
|------|-------------|
| `walkable_grid.py` | Generates `walkable_cells.json` — walkable grid, adjacency, obstacle heights, room cells |
| `precompute_difficulty.py` | Generates `difficulty_scores.json` — all (init, goal) pairs with D scores |
| `batch_precompute.py` | Orchestrates walkable grid + difficulty + PNG generation for multiple scenes in parallel |
| `run_preprocess.sh` | One-command CLI entry point (activates conda, runs batch_precompute) |
| `README.md` | English usage guide for preprocessing tools |

### Dev-only files (stay in dev branch, NOT in PR)

| File | Description |
|------|-------------|
| `test_camera_reloc.py` | Test script — renders BFS solution replay, FOV maps, coverage curves |
| `visualize_vis.py` | Vis score visualization — renders camera images sorted by vis score |
| `pipeline.md` | Detailed pipeline documentation (English + Chinese) |
| `algorithm.md` | Algorithm pseudocode + performance benchmarks (Chinese) |
| `review.md` | This file |
| `test_viewer.html` | Temporary HTML viewer |
| `scene_preprocessor/sampling.py` | Unused |
| `scene_preprocessor/manifest_meta.py` | Unused |

### Pre-computed data (per scene, alongside USD files)

| File | Description |
|------|-------------|
| `walkable_cells.json` | Grid cells, adjacency, height_map, room_cells, connected components |
| `difficulty_scores.json` | All valid (init, goal) pairs with D score, path length, turns |
| `walkable_grid.png` | Visualization: room colors + door bridges + non-walkable areas |

---

## 3. Architecture & Framework Alignment

### Base class inheritance

```
CameraRelocEnv          → BaseSpatialEnv(DirectRLEnv)
CameraRelocEnvCfg       → BaseSpatialEnvCfg(DirectRLEnvCfg)
CameraRelocSceneCfg     → BaseSpatialSceneCfg(InteractiveSceneCfg)
CameraRelocVLMEnv       → BaseVLMEnv
CameraRelocVLMEnvCfg    → VLMEnvCfg
CameraRelocMetrics      → BaseTaskMetrics
```

### Required method implementations

| Method | Class | Status | Notes |
|--------|-------|--------|-------|
| `__init__()` | Env | ✓ | Scene USD loading, walkable grid init, RNG setup |
| `_setup_scene()` | Env | ✓ | Calls `super()._setup_scene()`, sets up dataset-specific lighting |
| `_pre_physics_step(actions)` | Env | ✓ | 2-cell atomic moves with adjacency validation, rotation |
| `_apply_action()` | Env | ✓ | No-op (navigation handled in `_pre_physics_step`) |
| `_get_observations()` | Env | ✓ | Returns `{"policy": zeros, "image": [[goal, current] or [current]]}` |
| `_get_rewards()` | Env | ✓ | Returns zeros (VLM task, no RL reward) |
| `_get_dones()` | Env | ✓ | `terminated` on submit, `success` on exact pos+yaw match |
| `_reset_idx(env_ids)` | Env | ✓ | Render-twice reset: goal image → init position |
| `create_vlm_env()` | Env | ✓ | Returns `CameraRelocVLMEnv(self, CameraRelocVLMEnvCfg())` |
| `create_metrics()` | Env | ✓ | Returns `CameraRelocMetrics()` |
| `episode_info()` | Env | ✓ | Returns per-env goal/final pos, yaw, bfs_distance |
| `parse_action(text)` | VLMEnv | ✓ | Regex extraction of action keywords |
| `format_observation(env_idx, info)` | VLMEnv | ✓ | System prompt + IMAGE_PLACEHOLDER |
| `sample_random_action(env_idx)` | VLMEnv | ✓ | Random non-submit action |

### K×B parallelism

- `num_envs = num_variations × num_repeats`
- Variation assignment: `_variation_ids = env_id // num_repeats`
- Per-variation: walkable grid, adjacency, height_map, room_cells, precomputed pairs
- Coordinate shift: precomputed pairs in scene-absolute coords → shifted to env-relative on load

### Config decorators

- `@configclass` for `CameraRelocSceneCfg`, `CameraRelocEnvCfg` ✓
- `@dataclass` for `CameraRelocVLMEnvCfg` ✓
- No nesting of configs ✓

### Gym registration

```python
gym.register(
    id="SpatialGym-CameraReloc-v0",
    entry_point=f"{__name__}.camera_relocalization_env:CameraRelocEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.camera_relocalization_env_cfg:CameraRelocEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
```

Uses `f"{__name__}:ClassName"` pattern, no hardcoded module paths.

---

## 4. Preprocessing Pipeline

### Step 1: Walkable Grid (`walkable_grid.py`)

**Input:** Scene directory with dataset-specific files (rooms.json / boundary_points.json / YAML+SDF)

**Process:**
1. Extract room polygons (per dataset format)
2. Shrink polygons inward by `WALL_MARGIN = 0.1m`
3. Extract obstacles as AABB with height (`Obstacle(x_min, x_max, y_min, y_max, z_top)`)
4. Generate grid at `GRID_STEP = 0.25m`
5. Mark cells blocked by obstacles (AABB expanded by `OBSTACLE_MARGIN = 0.15m`)
6. Build height_map: `max(z_top)` per blocked cell
7. Add door bridge cells (multi-room scenes)
8. Compute 4-directional adjacency (cross-wall prevention via room_id check)
9. Find connected components via BFS

**Output:** `walkable_cells.json`
```json
{
  "step": 0.25,
  "cells": [[ix, iy], ...],
  "room_ids": {"ix,iy": [room_idx, ...], ...},
  "adjacency": {"ix,iy": [east, north, west, south], ...},
  "components": [[cell_idx, ...], ...],
  "height_map": {"ix,iy": z_top, ...},
  "room_cells": [[ix, iy], ...]
}
```

### Step 2: 3D FOV & Difficulty Scores (`precompute_difficulty.py`)

**Process:**
1. Enumerate valid states: main component × parity filter × min depth ≥ 2 × 4 yaws
2. Ray cast 30×30 = 900 3D rays per state → `W_matrix (N_states × N_cells)`
3. Compute omnidirectional vis per position (sum of 4 yaw FOV scores) → filter goals
4. Pre-compute N×N relevance matrix: `rel_matrix[gi] = min(W_matrix, W_matrix[gi]).sum(axis=1) / W_sums`
5. For each valid goal: capped reverse BFS (max_depth=30) → for each reachable init: reconstruct path → compute D score
6. D = path_length × (1 - weighted_coverage_AUC) × (1 - weighted_relevance_AUC)
7. Decay: `α^(i/max(N-1,1))` with α=0.5 (path-length-proportional)

**Output:** `difficulty_scores.json`
```json
{
  "config": {"camera_height": 1.6, "h_fov_deg": 90, "v_fov_deg": 90, ...},
  "stats": {"n_states": 348, "n_pairs": 104652, ...},
  "pairs": [
    {"goal": [ix, iy, yaw], "init": [ix, iy, yaw], "d": 5.2, "len": 8, "turns": 3},
    ...
  ]
}
```

### Step 3: Batch Processing (`batch_precompute.py`)

- Auto-detects dataset type per scene (InteriorAgent / InternScenes / SceneSmith)
- Scene-level parallelism via `ProcessPoolExecutor`
- Caches: skips if output files already exist (use `--force` to regenerate)
- Also generates `walkable_grid.png` (room colors + door bridges visualization)

### Supported datasets

| Dataset | Scenes | Room source | Obstacle source | pxr needed? |
|---------|--------|------------|-----------------|-------------|
| InteriorAgent | 25 | `rooms.json` | USDA + pxr mesh bbox | Yes |
| InternScenes | 120 | `StructureMesh/boundary_points.json` | `layout.json` | No |
| SceneSmith | 208 | `room_geometry/*.sdf` + YAML | YAML + SDF/OBJ/GLTF | No |

### Performance

| Metric | Value |
|--------|-------|
| Test subset (15 scenes, 4 workers) | ~2.0 min |
| Full dataset estimate (353 scenes, 4 workers) | ~25 min |
| Largest scene (kujiale_0003, 1012 states) | ~108s |

---

## 5. 3D Ray Casting Details

```
Camera at grid position (ix, iy), height 1.6m, facing yaw ∈ {0°, 90°, 180°, 270°}

30 horizontal × 30 vertical = 900 rays in 90°×90° FOV cone

Ray direction: (cos(h)·cos(v), sin(h)·cos(v), sin(v))

Step along ray (s = 1..30):
  XY position (grid units): rx = ix + dx·s, ry = iy + dy·s → cell = (round(rx), round(ry))
  Z position (metres): rz = 1.6 + dz·s·0.25

  Stop conditions (checked in order):
    1. rz ≤ 0             → hit ground → mark visible, stop
    2. cell ∉ room_cells  → wall/room boundary → stop (NOT marked visible)
    3. height_map[cell] > 0 AND rz ≤ height_map[cell] → obstacle → mark visible, stop
    4. Otherwise           → ray passes through → mark visible, continue

  Near blind zone: cells within skip_near=1 step not marked (prevents self-cell dominating)

Weight per cell = (rays_reaching_cell / 900) / max(distance, 1.0)

Key behaviors:
  - Short furniture (0.4m table): most rays pass over → cells behind visible
  - Tall furniture (2.0m wardrobe): blocks nearly all rays → cells behind hidden
  - Medium furniture (0.8m sofa): partial occlusion → reduced weight behind

Obstacle representation: AABB expanded by 0.15m margin, z_top from dataset
  - InteriorAgent: pxr mesh bbox → translate_z + bbox_max_z × |scale_z|
  - InternScenes: layout.json → center_z + half_height
  - SceneSmith: SDF <box> size / collision OBJ max_z / GLTF accessor
```

---

## 6. Difficulty Score Formula

```
D = L × (1 - Acov) × (1 - Arel)

Where:
  L    = BFS path length (≤ 30 steps)
  Acov = weighted AUC of cumulative coverage curve
  Arel = weighted AUC of per-step relevance curve

Coverage(i) = Σ min(cumulative_fov[c], W_goal[c]) / Σ W_goal[c]
  - cumulative_fov = element-wise max of W[s_0], ..., W[s_i] along path
  - Monotonically non-decreasing
  - Cannot be pre-computed (path-dependent)

Relevance(i) = Σ min(W[s_i][c], W_goal[c]) / Σ W[s_i][c]
  - Per-step, path-independent → pre-computed in N×N rel_matrix

Weights(i) = α^(i / max(N-1, 1)), α = 0.5
  - First step: weight = 1.0
  - Last step: weight = 0.5 (regardless of path length)

Difficulty ranges:
  D1 [0, 5)   Easy   — short path, high visual overlap
  D2 [5, 10)  Medium — moderate path, partial overlap
  D3 [10, 20) Hard   — long path, little overlap
  D ≥ 20      Discarded (unrealistic for agent)
```

---

## 7. Metrics

`CameraRelocMetrics(BaseTaskMetrics)` computes:

### Scalar metrics

| Metric | Description | Source |
|--------|-------------|--------|
| `success_rate` | Fraction with exact pos+yaw match | Base class (from `traj[-1]["success"]`) |
| `avg_reward` | Mean reward | Base class |
| `submit_rate` | Fraction that called "submit" | Per-env action scan |
| `avg_position_error_m` | Mean 2D Euclidean distance to goal | From `episode_info` |
| `avg_heading_error_deg` | Mean angular yaw error | From `episode_info` |
| `avg_action_efficiency` | Mean (optimal BFS steps / actual steps) | From `episode_info` |

### Per-env details

`position_error_m`, `heading_error_deg`, `action_efficiency`, `success`, `submitted`, `bfs_distance`, `actual_steps`, `action_sequence`

**Important:** Success is read from trajectory `traj[-1]["success"]` — computed by env as exact match (`terminated & pos_match & yaw_match`), NOT recalculated with arbitrary thresholds.

---

## 8. Navigation Action Space

| ID | Action | Effect |
|----|--------|--------|
| 0 | `noop` | No movement (implicit fallback) |
| 1 | `move_forward` | Translate 0.5m (2 grid cells) in current yaw direction |
| 2 | `turn_left` | Rotate 90° counterclockwise (yaw_idx + 1 mod 4) |
| 3 | `turn_right` | Rotate 90° clockwise (yaw_idx - 1 mod 4) |
| 4 | `turnaround` | Rotate 180° (yaw_idx + 2 mod 4) |
| 5 | `submit` | Declare task complete |

- Yaw directions: 0=East (0°), 1=North (90°), 2=West (180°), 3=South (270°)
- Movement validation: `move_forward` is a 2-cell atomic move; BOTH intermediate and target cells must pass adjacency check
- Grid step: 0.25m per cell, move step: 0.5m = 2 cells

---

## 9. CLAUDE.md Compliance Checklist

| Requirement | Status | Notes |
|------------|--------|-------|
| No Chinese in code | ✓ | All comments, docstrings, strings in English |
| Simple, short, clear, concise | ✓ | |
| Modular | ✓ | Env / VLMEnv / Metrics / Preprocessing cleanly separated |
| Type annotations on every function signature | ✓ | AST-verified: all functions have return types |
| Avoid `Any` unless unavoidable | ✓ | Only in metrics (matching base class signature) |
| Google-style docstrings | ✓ | One-liner for trivial, full for public APIs |
| No VLM logic inside env | ✓ | Isolated in `CameraRelocVLMEnv` |
| Strict config boundaries | ✓ | `EnvCfg`, `VLMEnvCfg` independent, no nesting |
| `@configclass` for env configs | ✓ | `CameraRelocSceneCfg`, `CameraRelocEnvCfg` |
| `@dataclass` for VLMEnvCfg | ✓ | `CameraRelocVLMEnvCfg` |
| `f"{__name__}:ClassName"` in gym.register | ✓ | No hardcoded module paths |
| No hardcoded absolute paths | ✓ | Verified via grep |
| No unused imports | ✓ | Verified via AST |
| No dead code | ✓ | Audited: removed `visible_cells()`, `_NOOP`, `_REV_DIR`, undeclared VLM actions |
| No Manager-based workflow | ✓ | DirectRLEnv only |
| No prim creation after sim.reset() | ✓ | |
| No separate CSS/JS files | ✓ | |
| No Hydra dependency | ✓ | |

---

## 10. Senior's Specific Requirements

| Requirement | Status |
|------------|--------|
| No Chinese in code going to main | ✓ |
| Only clean, minimal code in main repo | ✓ — dev files stay in branch |
| Code should be simple, clean, concise, modular | ✓ |
| PR code will be strictly reviewed | Ready for review |
| Filter/dev scripts stay in own branch | ✓ — test_camera_reloc.py, visualize_vis.py NOT in PR |
| Assets/preprocessing in assets/utils | ✓ — `assets/utils/camera_relocalization/` |
| Scene data on HuggingFace | Data already on HF, pre-computed files to be uploaded |
| Manifest system for scene registration | TODO: transition from `scene_usds: list[str]` to `manifest.json` |

---

## 11. Known Limitations

1. **Obstacle AABB approximation**: hollow spaces (e.g. under tables) treated as solid
2. **InteriorAgent requires pxr**: conda spatialgym env needed for mesh bbox extraction
3. **SceneSmith rendering**: IsaacSim occasionally hangs on complex SceneSmith house scenes
4. **Camera params pending**: FOV 90°, height 1.6m — senior suggested 70° FOV, 1.5m height (not yet changed)
5. **Difficulty thresholds preliminary**: D1[0,5) D2[5,10) D3[10,20) based on test subset — recalibrate on full dataset
6. **Coverage bottleneck**: cumulative coverage requires path-sequential computation, cannot be fully pre-computed

---

## 12. Verification Commands

```bash
# Full preprocessing pipeline (all scenes)
cd assets/utils/camera_relocalization
./run_preprocess.sh /path/to/data --scene-workers 4

# Force regenerate
./run_preprocess.sh /path/to/data --scene-workers 4 --force

# Verify output files exist
find /path/to/data -name "walkable_cells.json" | wc -l
find /path/to/data -name "difficulty_scores.json" | wc -l

# Test scenario rendering (requires IsaacSim + GPU)
PYTHONPATH=<isaaclab_paths>:<navigation_path> \
/home/user/isaacsim/python.sh test_camera_reloc.py \
    --scene-usd /path/to/scene.usda --difficulty 2 --num-scenarios 5 --headless

# Syntax verification
python3 -c "import ast; [ast.parse(open(f).read()) for f in ['__init__.py', 'camera_relocalization_env.py', 'camera_relocalization_env_cfg.py', 'camera_relocalization_metrics.py']]"

# Check for Chinese characters
grep -Prn '[\x{4e00}-\x{9fff}]' *.py

# Check for hardcoded paths
grep -rn '/home/user' *.py *.sh
```
