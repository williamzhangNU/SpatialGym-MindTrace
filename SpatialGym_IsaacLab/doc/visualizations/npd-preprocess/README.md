# NPD Preprocess Validation

> Source: `assets/utils/generators/environmental/novel_path_discovery/run_preprocess.sh`
> Coverage: 13-scene `test_subset` (13,433 accepted pairs after the full NPD phase-2 filter chain: `state_iou ≤ 0.35` → `L_opt ∈ [6, 12]` → waypoint-k=1 acceptance — `grid_iou ≤ 0.7` + `fov_iou ≥ 0.7` + shape constraints + ≤80 waypoint tries).

## Aggregate distributions (post tier filter)

NPD difficulty:
`d_score = L_demo × (2 − fov_iou)` (path-cumulative fov_iou, not single-pose).
Tier thresholds: **d1 ≤ 13.0 < d2 ≤ 15.5 < d3** — drawn as vertical lines on the d_score plot.

| Tier | `d_score` range | share of test_subset |
|---|---|---|
| d1 | (0, 13.0]   | 4,707 (35.0%) |
| d2 | (13.0, 15.5] | 4,551 (33.9%) |
| d3 | (15.5, ∞)   | 4,175 (31.1%) |

Distribution is balanced across tiers (max-gap 3.9%), confirming the thresholds were tuned for roughly-uniform splits.

| `d_score` (tier-stacked + threshold lines) | `L_demo` per tier (3 subplots) |
|---|---|
| ![](dist_d_score.png) | ![](dist_L_demo_per_bucket.png) |

## Sample scene — `kujiale_0035` (interioragent)

Walkable bitmap (white = walkable cell, dark = wall):

![walkable_grid](walkable_grid.png)

NPD demo paths are 1-waypoint detours: agent's demo route goes Start → Waypoint → Goal, longer than the BFS optimum so the agent can do better. One pair per tier below; pose tuple `(ix, iy, yaw_idx)`, cell scale 0.25 m, 4 cardinal yaws.

| Tier | Pair | `L_opt` / `L_demo` | `d_score` | `fov_iou` (path) | overlay (walkable + demo) | init | waypoint | goal |
|---|---|---|---|---|---|---|---|---|
| **d1** | init=[-14, 10, 1] → wp=[-12, 10, 3] → goal=[-18, 8, 0]  | 6 / 9   | 9.103  | 0.9885 | ![](sample_d1_overlay.png) | ![](sample_d1_init.png) | ![](sample_d1_waypoint.png) | ![](sample_d1_goal.png) |
| **d2** | init=[-6, 8, 2]   → wp=[-12, 10, 1] → goal=[-18, 8, 0]  | 7 / 12  | 13.634 | 0.8638 | ![](sample_d2_overlay.png) | ![](sample_d2_init.png) | ![](sample_d2_waypoint.png) | ![](sample_d2_goal.png) |
| **d3** | init=[-8, 10, 2]  → wp=[-14, 8, 0]  → goal=[-18, 14, 0] | 9 / 14  | 15.613 | 0.8848 | ![](sample_d3_overlay.png) | ![](sample_d3_init.png) | ![](sample_d3_waypoint.png) | ![](sample_d3_goal.png) |

At runtime the env writes `max_step = ⌈0.85 · L_demo⌉` — the agent must reach the goal in fewer steps than the demo, so success implies a strictly shorter path.

## Files

| File | Content |
|---|---|
| `manifest_entry.json` | Complete NPD manifest entry for `kujiale_0035`. |
| `sample_pairs_info.json` | The three picked pairs above (`init`, `goal`, `waypoint`, `L_opt`, `L_demo`, `d_score`, `fov_iou`, `tier`, `demo_path`). |
| `dist_d_score.png`, `dist_L_demo_per_bucket.png` | Aggregate distributions over the 13-scene test_subset. |
| `walkable_grid.png` | Per-scene walkable bitmap. |
| `sample_d{1,2,3}_{init,waypoint,goal}.png` | First-person renders at the picked pair poses. |
| `sample_d{1,2,3}_overlay.png` | Walkable bitmap with demo polyline + S / wp / G markers (per tier). |
