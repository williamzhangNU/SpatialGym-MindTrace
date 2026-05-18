# CR Preprocess Validation

> Source: `assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh`
> Coverage: the bundled `test_subset` across the three datasets (interioragent / internscenes-gen / scenesmith).

## Aggregate distributions (post tier filter)

Pairs are pre-filtered by `DIFFICULTY_CONSTRAINTS` — a joint constraint on
`d_score = L_opt × (1 − weighted_coverage_auc) × (1 − weighted_relevance_auc)`
(visibility-driven path difficulty) and BFS path length `L_opt`. The plots below were produced over a 41,293-pair preprocess snapshot used to verify the tier distribution:

| Tier | `d_score` range | `L_opt` range | share |
|---|---|---|---|
| d1 | [0.0, 1.5)  | [1, 6]  | 15,899 (38.5%) |
| d2 | [1.5, 2.5)  | [7, 11] | 12,162 (29.5%) |
| d3 | [2.5, 5.0]  | [12, 20] | 13,232 (32.0%) |

The split is skewed toward d1 — short paths with high cross-state FOV overlap are the most common geometry; the joint filter doesn't try to force uniform shares across tiers. The per-scene `sample_pairs_info.json` and `manifest_entry.json` files are independent samples drawn from the bundled `test_subset` and may differ in pair counts.

| `L_opt` distribution | `d_score` distribution |
|---|---|
| ![L opt distribution](dist_L_opt.png) | ![d score distribution](dist_d_score.png) |

## Sample scenes (one per dataset)

Each per-scene subdir contains: `walkable_grid.png` (per-cell bitmap), `manifest_entry.json` (runtime-loadable, paths relative), `sample_pairs_info.json` (the 3 picked pairs), `sample_d{1,2,3}_{init,goal,overlay}.png`.
Pose tuple `(ix, iy, yaw_idx)` with cell scale 0.25 m and 4 cardinal yaws. `L_opt` is the BFS shortest-step distance.

### interioragent — [`interioragent_kujiale_0035/`](interioragent_kujiale_0035/)

![walkable_grid](interioragent_kujiale_0035/walkable_grid.png)

| Tier | Pair | `L_opt` | `d_score` | `fov_iou` | overlay | init view | goal view |
|---|---|---|---|---|---|---|---|
| **d1** | init=[-16, 8, 1] → goal=[-18, 8, 0] | 3  | 1.172 | 0.1592 | ![tier 1 path overlay](interioragent_kujiale_0035/sample_d1_overlay.png) | ![tier 1 init view](interioragent_kujiale_0035/sample_d1_init.png) | ![tier 1 goal view](interioragent_kujiale_0035/sample_d1_goal.png) |
| **d2** | init=[-6, 8, 2]  → goal=[-18, 8, 0] | 7  | 1.970 | 0.2961 | ![tier 2 path overlay](interioragent_kujiale_0035/sample_d2_overlay.png) | ![tier 2 init view](interioragent_kujiale_0035/sample_d2_init.png) | ![tier 2 goal view](interioragent_kujiale_0035/sample_d2_goal.png) |
| **d3** | init=[2, 10, 0]  → goal=[-18, 8, 0] | 14 | 4.003 | 0.0206 | ![tier 3 path overlay](interioragent_kujiale_0035/sample_d3_overlay.png) | ![tier 3 init view](interioragent_kujiale_0035/sample_d3_init.png) | ![tier 3 goal view](interioragent_kujiale_0035/sample_d3_goal.png) |

### scenesmith — [`scenesmith_scene_099/`](scenesmith_scene_099/)

![walkable_grid](scenesmith_scene_099/walkable_grid.png)

| Tier | Pair | `L_opt` | `d_score` | `fov_iou` | overlay | init view | goal view |
|---|---|---|---|---|---|---|---|
| **d1** | init=[10, 10, 1] → goal=[8, 10, 0] | 3  | 1.438 | 0.1222 | ![tier 1 path overlay](scenesmith_scene_099/sample_d1_overlay.png) | ![tier 1 init view](scenesmith_scene_099/sample_d1_init.png) | ![tier 1 goal view](scenesmith_scene_099/sample_d1_goal.png) |
| **d2** | init=[18, 10, 1] → goal=[8, 10, 0] | 7  | 1.795 | 0.2697 | ![tier 2 path overlay](scenesmith_scene_099/sample_d2_overlay.png) | ![tier 2 init view](scenesmith_scene_099/sample_d2_init.png) | ![tier 2 goal view](scenesmith_scene_099/sample_d2_goal.png) |
| **d3** | init=[24, 14, 2] → goal=[8, 10, 0] | 12 | 4.234 | 0.2668 | ![tier 3 path overlay](scenesmith_scene_099/sample_d3_overlay.png) | ![tier 3 init view](scenesmith_scene_099/sample_d3_init.png) | ![tier 3 goal view](scenesmith_scene_099/sample_d3_goal.png) |

### internscenes-gen — [`internscenes-gen_7209/`](internscenes-gen_7209/)

![walkable_grid](internscenes-gen_7209/walkable_grid.png)

| Tier | Pair | `L_opt` | `d_score` | `fov_iou` | overlay | init view | goal view |
|---|---|---|---|---|---|---|---|
| **d1** | init=[35, 53, 1] → goal=[33, 53, 1] | 3  | 0.019 | 0.8139 | ![tier 1 path overlay](internscenes-gen_7209/sample_d1_overlay.png) | ![tier 1 init view](internscenes-gen_7209/sample_d1_init.png) | ![tier 1 goal view](internscenes-gen_7209/sample_d1_goal.png) |
| **d2** | init=[35, 61, 0] → goal=[33, 53, 1] | 8  | 2.494 | 0.2009 | ![tier 2 path overlay](internscenes-gen_7209/sample_d2_overlay.png) | ![tier 2 init view](internscenes-gen_7209/sample_d2_init.png) | ![tier 2 goal view](internscenes-gen_7209/sample_d2_goal.png) |
| **d3** | init=[39, 67, 3] → goal=[33, 53, 1] | 12 | 4.337 | 0.2483 | ![tier 3 path overlay](internscenes-gen_7209/sample_d3_overlay.png) | ![tier 3 init view](internscenes-gen_7209/sample_d3_init.png) | ![tier 3 goal view](internscenes-gen_7209/sample_d3_goal.png) |

`fov_iou` here is the static preprocess-time IoU between the init view and the goal view — lower means the agent sees very different content at start vs. goal (harder tier).

## Files

| File | Content |
|---|---|
| `dist_L_opt.png`, `dist_d_score.png` | Aggregate distributions over the calibration preprocess snapshot referenced above. |
| `<dataset>_<scene>/manifest_entry.json` | Runtime-loadable manifest entry (paths relative). |
| `<dataset>_<scene>/sample_pairs_info.json` | The 3 picked pairs per scene (`init`, `goal`, `L_opt`, `d_score`, `fov_iou`, `tier`). |
| `<dataset>_<scene>/walkable_grid.png` | Per-scene walkable bitmap (preprocess output). |
| `<dataset>_<scene>/sample_d{1,2,3}_{init,goal}.png` | First-person renders at the picked pair poses. |
| `<dataset>_<scene>/sample_d{1,2,3}_overlay.png` | Walkable bitmap with BFS-shortest corridor + S / G markers (per tier). |
