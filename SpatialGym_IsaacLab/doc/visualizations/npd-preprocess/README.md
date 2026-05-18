# NPD Preprocess Validation

> Source: `assets/utils/generators/environmental/novel_path_discovery/run_preprocess.sh`
> Pipeline: full NPD phase-2 filter chain — `state_iou ≤ 0.35` → `L_opt ∈ [6, 12]` → waypoint-k=1 acceptance (`grid_iou ≤ 0.7` + `fov_iou ≥ 0.7` + shape constraints + ≤80 waypoint tries).

## Aggregate distributions (post tier filter)

NPD difficulty:
`d_score = L_demo × (2 − fov_iou)` (path-cumulative fov_iou, not single-pose).
Tier thresholds: **d1 ≤ 13.0 < d2 ≤ 15.5 < d3** — drawn as vertical lines on the d_score plot.

The plots below were produced over a 13,433-pair preprocess snapshot used to calibrate the tier thresholds:

| Tier | `d_score` range | share |
|---|---|---|
| d1 | (0, 13.0]   | 4,707 (35.0%) |
| d2 | (13.0, 15.5] | 4,551 (33.9%) |
| d3 | (15.5, ∞)   | 4,175 (31.1%) |

Distribution is balanced across tiers (max-gap 3.9%), confirming the thresholds were tuned for roughly-uniform splits. The per-scene `sample_pairs_info.json` and `manifest_entry.json` files in this folder are independent samples drawn from the bundled `test_subset` and may differ in pair counts.

| `d_score` (tier-stacked + threshold lines) | `L_demo` per tier (3 subplots) |
|---|---|
| ![d score distribution](dist_d_score.png) | ![L demo per bucket distribution](dist_L_demo_per_bucket.png) |

## Sample scenes (one per dataset)

Each per-scene subdir contains: `walkable_grid.png` (per-cell bitmap), `manifest_entry.json` (runtime-loadable, paths relative), `sample_pairs_info.json` (the 3 picked pairs with reconstructed `demo_path`), `sample_d{1,2,3}_{init,waypoint,goal,overlay}.png`. Pose tuple `(ix, iy, yaw_idx)` with cell scale 0.25 m and 4 cardinal yaws. NPD demo paths are 1-waypoint detours: Start → Waypoint → Goal, longer than the BFS optimum so the agent can do better.

### interioragent — [`interioragent_kujiale_0035/`](interioragent_kujiale_0035/)

![walkable_grid](interioragent_kujiale_0035/walkable_grid.png)

| Tier | Pair | `L_opt` / `L_demo` | `d_score` | `fov_iou` | overlay | init | waypoint | goal |
|---|---|---|---|---|---|---|---|---|
| **d1** | init=[-14, 10, 1] → wp=[-12, 10, 3] → goal=[-18, 8, 0]  | 6 / 9  | 9.103  | 0.9885 | ![tier 1 path overlay](interioragent_kujiale_0035/sample_d1_overlay.png) | ![tier 1 init view](interioragent_kujiale_0035/sample_d1_init.png) | ![tier 1 waypoint view](interioragent_kujiale_0035/sample_d1_waypoint.png) | ![tier 1 goal view](interioragent_kujiale_0035/sample_d1_goal.png) |
| **d2** | init=[-6, 8, 2]   → wp=[-12, 10, 1] → goal=[-18, 8, 0]  | 7 / 12 | 13.634 | 0.8638 | ![tier 2 path overlay](interioragent_kujiale_0035/sample_d2_overlay.png) | ![tier 2 init view](interioragent_kujiale_0035/sample_d2_init.png) | ![tier 2 waypoint view](interioragent_kujiale_0035/sample_d2_waypoint.png) | ![tier 2 goal view](interioragent_kujiale_0035/sample_d2_goal.png) |
| **d3** | init=[-8, 10, 2]  → wp=[-14, 8, 0]  → goal=[-18, 14, 0] | 9 / 14 | 15.613 | 0.8848 | ![tier 3 path overlay](interioragent_kujiale_0035/sample_d3_overlay.png) | ![tier 3 init view](interioragent_kujiale_0035/sample_d3_init.png) | ![tier 3 waypoint view](interioragent_kujiale_0035/sample_d3_waypoint.png) | ![tier 3 goal view](interioragent_kujiale_0035/sample_d3_goal.png) |

### scenesmith — [`scenesmith_scene_099/`](scenesmith_scene_099/)

![walkable_grid](scenesmith_scene_099/walkable_grid.png)

| Tier | Pair | `L_opt` / `L_demo` | `d_score` | `fov_iou` | overlay | init | waypoint | goal |
|---|---|---|---|---|---|---|---|---|
| **d1** | init=[12, 12, 1] → wp=[14, 10, 2] → goal=[8, 10, 0] | 6 / 9  | 9.412  | 0.9542 | ![tier 1 path overlay](scenesmith_scene_099/sample_d1_overlay.png) | ![tier 1 init view](scenesmith_scene_099/sample_d1_init.png) | ![tier 1 waypoint view](scenesmith_scene_099/sample_d1_waypoint.png) | ![tier 1 goal view](scenesmith_scene_099/sample_d1_goal.png) |
| **d2** | init=[16, 12, 1] → wp=[14, 16, 2] → goal=[8, 10, 0] | 8 / 13 | 13.285 | 0.9781 | ![tier 2 path overlay](scenesmith_scene_099/sample_d2_overlay.png) | ![tier 2 init view](scenesmith_scene_099/sample_d2_init.png) | ![tier 2 waypoint view](scenesmith_scene_099/sample_d2_waypoint.png) | ![tier 2 goal view](scenesmith_scene_099/sample_d2_goal.png) |
| **d3** | init=[20, 12, 1] → wp=[16, 16, 2] → goal=[8, 10, 0] | 10 / 17| 17.372 | 0.9781 | ![tier 3 path overlay](scenesmith_scene_099/sample_d3_overlay.png) | ![tier 3 init view](scenesmith_scene_099/sample_d3_init.png) | ![tier 3 waypoint view](scenesmith_scene_099/sample_d3_waypoint.png) | ![tier 3 goal view](scenesmith_scene_099/sample_d3_goal.png) |

### internscenes-gen — [`internscenes-gen_7209/`](internscenes-gen_7209/)

![walkable_grid](internscenes-gen_7209/walkable_grid.png)

| Tier | Pair | `L_opt` / `L_demo` | `d_score` | `fov_iou` | overlay | init | waypoint | goal |
|---|---|---|---|---|---|---|---|---|
| **d1** | init=[35, 57, 0] → wp=[33, 59, 0] → goal=[33, 53, 1] | 6 / 10 | 10.122 | 0.9878 | ![tier 1 path overlay](internscenes-gen_7209/sample_d1_overlay.png) | ![tier 1 init view](internscenes-gen_7209/sample_d1_init.png) | ![tier 1 waypoint view](internscenes-gen_7209/sample_d1_waypoint.png) | ![tier 1 goal view](internscenes-gen_7209/sample_d1_goal.png) |
| **d2** | init=[35, 61, 0] → wp=[39, 55, 1] → goal=[33, 53, 1] | 8 / 14 | 14.596 | 0.9574 | ![tier 2 path overlay](internscenes-gen_7209/sample_d2_overlay.png) | ![tier 2 init view](internscenes-gen_7209/sample_d2_init.png) | ![tier 2 waypoint view](internscenes-gen_7209/sample_d2_waypoint.png) | ![tier 2 goal view](internscenes-gen_7209/sample_d2_goal.png) |
| **d3** | init=[37, 63, 3] → wp=[39, 59, 1] → goal=[33, 53, 1] | 9 / 14 | 16.073 | 0.8519 | ![tier 3 path overlay](internscenes-gen_7209/sample_d3_overlay.png) | ![tier 3 init view](internscenes-gen_7209/sample_d3_init.png) | ![tier 3 waypoint view](internscenes-gen_7209/sample_d3_waypoint.png) | ![tier 3 goal view](internscenes-gen_7209/sample_d3_goal.png) |

At runtime the env writes `max_step = ⌈0.85 · L_demo⌉` per pair — the agent must reach the goal in fewer atomic steps than the demo, so success implies a strictly shorter path. `demo_path` in `sample_pairs_info.json` is the actual preprocess-time output (passes [`_path_shape_ok`](../../../assets/utils/generators/environmental/novel_path_discovery/precompute_npd_demo.py): cell-level self-avoid + ≤3 consecutive forwards + ≥4 turns).

## Files

| File | Content |
|---|---|
| `dist_d_score.png`, `dist_L_demo_per_bucket.png` | Aggregate distributions over the calibration preprocess snapshot referenced above. |
| `<dataset>_<scene>/manifest_entry.json` | NPD manifest entry (paths relative). |
| `<dataset>_<scene>/sample_pairs_info.json` | The 3 picked pairs per scene (`init`, `goal`, `waypoint`, `L_opt`, `L_demo`, `d_score`, `fov_iou`, `grid_iou`, `tier`, `demo_path`). |
| `<dataset>_<scene>/walkable_grid.png` | Per-scene walkable bitmap. |
| `<dataset>_<scene>/sample_d{1,2,3}_{init,waypoint,goal}.png` | First-person renders at the picked pair poses. |
| `<dataset>_<scene>/sample_d{1,2,3}_overlay.png` | Walkable bitmap with BFS-shortest corridor + demo polyline + S / wp / G markers. |
