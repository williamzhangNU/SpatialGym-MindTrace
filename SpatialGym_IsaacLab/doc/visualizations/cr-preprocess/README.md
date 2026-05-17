# CR Preprocess Validation

> Source: `assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh`
> Coverage: 13-scene `test_subset` across the three datasets (interioragent / internscenes-gen / scenesmith).

## Aggregate distributions (post tier filter)

Pairs are pre-filtered by `DIFFICULTY_CONSTRAINTS` — a joint constraint on
`d_score = L_opt × (1 − weighted_coverage_auc) × (1 − weighted_relevance_auc)`
(visibility-driven path difficulty) and BFS path length `L_opt`. Aggregate over
the 13-scene `test_subset` (41,293 pairs after the joint filter):

| Tier | `d_score` range | `L_opt` range | share of test_subset |
|---|---|---|---|
| d1 | [0.0, 1.5)  | [1, 6]  | 15,899 (38.5%) |
| d2 | [1.5, 2.5)  | [7, 11] | 12,162 (29.5%) |
| d3 | [2.5, 5.0]  | [12, 20] | 13,232 (32.0%) |

The split is skewed toward d1 — short paths with high cross-state FOV overlap are the most common geometry; the joint filter doesn't try to force uniform shares across tiers.

| `L_opt` distribution | `d_score` distribution |
|---|---|
| ![](dist_L_opt.png) | ![](dist_d_score.png) |

## Sample scene — `kujiale_0035` (interioragent)

`walkable_grid.png` is a 1-pixel-per-cell bitmap (white = walkable, dark = wall / unreachable):

![walkable_grid](walkable_grid.png)

One pair per tier; pose tuple is `(ix, iy, yaw_idx)` with cell scale 0.25 m and 4 cardinal yaws.
`L_opt` is the BFS shortest-step distance (equals the env's runtime `bfs_distance`).

| Tier | Pair | `L_opt` | `d_score` | `fov_iou` (init→goal) | overlay (walkable + BFS) | init view | goal view |
|---|---|---|---|---|---|---|---|
| **d1** | init=[-16, 8, 1] → goal=[-18, 8, 0] | 3 | 1.172 | 0.1592 | ![](sample_d1_overlay.png) | ![](sample_d1_init.png) | ![](sample_d1_goal.png) |
| **d2** | init=[-6, 8, 2] → goal=[-18, 8, 0]   | 7 | 1.970 | 0.2961 | ![](sample_d2_overlay.png) | ![](sample_d2_init.png) | ![](sample_d2_goal.png) |
| **d3** | init=[2, 10, 0] → goal=[-18, 8, 0]   | 14 | 4.003 | 0.0206 | ![](sample_d3_overlay.png) | ![](sample_d3_init.png) | ![](sample_d3_goal.png) |

`fov_iou` here is the static preprocess-time IoU between the init view and the goal view — lower means the agent sees very different content at start vs. goal (harder tier).

## Files

| File | Content |
|---|---|
| `manifest_entry.json` | Complete manifest entry for `kujiale_0035` (runtime-loadable, paths relative). |
| `sample_pairs_info.json` | The three picked pairs above (`init`, `goal`, `L_opt`, `d_score`, `fov_iou`, `tier`). |
| `dist_L_opt.png`, `dist_d_score.png` | Aggregate distributions over the 13-scene `test_subset`. |
| `walkable_grid.png` | Per-scene walkable bitmap (preprocess output). |
| `sample_d{1,2,3}_{init,goal}.png` | First-person renders at the picked pair poses. |
| `sample_d{1,2,3}_overlay.png` | Walkable bitmap with BFS-shortest corridor + S / G markers (per tier). |
