# Novel Path Discovery — Scene Preprocessing

NPD-specific phase-2 of the environmental preprocessing pipeline. Runs on top
of the **shared phase-1** outputs (`visibility.json`, `fov_cells.json`,
`pair_candidates.json`) emitted by [`../precompute_state_graph.py`]
(../precompute_state_graph.py); writes one
`<scene>/novel_path_discovery/pairs.json` per scene with waypoint-k=1 demo
paths + difficulty tiers, then assembles per-dataset runtime manifests.

> Requires a conda env with `usd-core` (pxr); **must not** be the Isaac Sim env.
> See [`../../README.md`](../../README.md).

## Prerequisite — phase-1 outputs

NPD reuses the shared phase-1 outputs. Run camera_relocalization's batch
preprocess first (it produces phase-1 + CR's phase-2 in one pass):

```bash
cd ../camera_relocalization
./run_preprocess.sh /path/to/test_subset                  # all scenes
```

Or invoke phase-1 alone:

```bash
cd ..
python precompute_state_graph.py --dataset-dir /path/to/test_subset \
    --dataset-type interioragent
```

Scenes missing phase-1 outputs are skipped with `[SKIP]` by the NPD scripts.

## Pipeline

```bash
cd SpatialGym_IsaacLab/assets/utils/generators/environmental/novel_path_discovery/
./run_preprocess.sh /path/to/test_subset
```

This runs NPD phase-2 across all three dataset types (interioragent,
internscenes-gen, scenesmith), then writes four runtime manifests to
`<data-dir>/`: `manifest_npd.json` (all datasets) plus one per dataset
(`manifest_npd_{interioragent,internscenes-gen,scenesmith}.json`).

Runs cannot mix datasets at runtime (shared `/World/` lights would
contaminate neighbours), so benchmark entry points use the per-dataset
manifests.

### Targeted invocations

```bash
# Single scene
python precompute_npd_demo.py --scene-dir /path/to/<scene>

# One dataset
python precompute_npd_demo.py --dataset-dir /path/to/test_subset \
    --dataset-type internscenes-gen

# Re-run manifest only with stricter pair-count filter
python generate_npd_manifest.py --data-dir /path/to/test_subset \
    -o /path/to/manifest_npd.json --min-d1 100 --min-d2 50 --min-d3 10
```

## Algorithm — waypoint k=1 (locked)

Per pair from `pair_candidates.json`:

1. **Pre-filter**: drop unless `state_iou ≤ 0.35` and `L_opt ∈ [6, 12]`.
2. **Forward BFS** from `init` and **reverse BFS with parent** from `goal`
   over the state graph (4 yaws × walkable positions, forward = 2-cell move).
3. **Candidate waypoints**: states `w` with `pos(w) ∉ corridor_cells` and
   `pos(w) ∉ S/G 3×3 ring` such that
   `dist(S, w) + dist(w, G) ∈ [1.5·L_opt, 1.75·L_opt]`.
4. **Shape constraints** (each candidate, seeded-shuffle order, max 80 tries):
   demo = `BFS(S→w) ++ walk(w→G via parent)`; reject if cell revisit,
   `> 3` consecutive forward sub-steps, or `< 4` turn sub-steps.
5. **Overlap constraints**: grid-IoU(demo, corridor) ≤ 0.7 and
   FOV-IoU(demo, corridor) ≥ 0.7 (binary cell union of per-state visible
   cells, read from `fov_cells.json`).
6. **Accept first pass**; emit `{init, goal, L_opt, L_demo, state_iou,
   grid_iou, fov_iou, d_score, tier, waypoint, demo_path}`.

### Difficulty score + tiers (locked)

```
d_score = L_demo × (2 − fov_iou)

tier = 1  if d_score < 13     (easy)
       2  if d_score < 15.5   (medium)
       3  otherwise            (hard)
```

`L_demo` dominates; `fov_iou` only modulates within ±15%. With the locked
acceptance band (`fov_iou ≥ 0.7`), the multiplier sits in `[1.0, 1.3]`. See
[`../../../source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/tracker_diff_metrics.md`]
(../../../source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/tracker_diff_metrics.md)
for derivation + calibration.

### Determinism

Waypoint shuffle is seeded via `md5(scene_id|init|goal)` so output is
bit-identical across runs. Python's built-in `hash` is randomised across
processes — we avoid it for reproducibility.

## Outputs (per scene)

### `novel_path_discovery/pairs.json`

| Field | Meaning |
|---|---|
| `config` | Algorithm knobs: `state_iou_cap`, `L_opt_range`, `len_lo`/`len_hi`, `iou_theta`, `fov_iou_lo`, `max_consecutive_forwards`, `min_turns`, `max_waypoint_tries`, `tier_thresholds`. |
| `stats.n_candidates` | Total pairs in shared `pair_candidates.json`. |
| `stats.n_dropped_state_iou` / `.n_dropped_L_opt` | Pre-filter rejections. |
| `stats.n_eligible` | After pre-filter, fed into demo gen. |
| `stats.n_accept` | Successfully demoed pairs. |
| `stats.accept_rate` | `n_accept / n_eligible`. |
| `stats.count_d1` / `.count_d2` / `.count_d3` | Per-tier counts. |
| `pairs[i].init` / `.goal` | `[ix, iy, yaw]` start / goal state. |
| `pairs[i].L_opt` | Optimal BFS path length (state steps). |
| `pairs[i].L_demo` | Demo path length (state steps; will be `1.5·L_opt ≤ L_demo ≤ 1.75·L_opt`). |
| `pairs[i].state_iou` | Pre-filter S/G FOV-IoU (copy of `pair_candidates.json::state_iou`). |
| `pairs[i].grid_iou` | Grid-cell IoU between demo and original corridor (≤ 0.7). |
| `pairs[i].fov_iou` | **Path-cumulative** FOV-IoU: `\|FOV(demo) ∩ FOV(corridor)\| / \|union\|` over binary cell membership (≥ 0.7). NPD-specific — semantically different from CR's state-state `fov_iou`. See `tracker_implementation_notes.md §6.3`. |
| `pairs[i].d_score` | `L_demo × (2 − fov_iou)`. |
| `pairs[i].tier` | `1`/`2`/`3` (fixed thresholds 13/15.5 on `d_score`). |
| `pairs[i].waypoint` | `[ix, iy, yaw]` off-corridor anchor state. |
| `pairs[i].demo_path` | `[[ix, iy, yaw], …]` full state-by-state demo (state graph steps). |

### Runtime manifest entry

```json
{
  "id": "kujiale_0003",
  "usd": "interioragent/kujiale_0003/kujiale_0003.usda",
  "dataset_type": "interioragent",
  "walkable_cells": "interioragent/kujiale_0003/walkable_cells.json",
  "pairs": "interioragent/kujiale_0003/novel_path_discovery/pairs.json",
  "visibility": "interioragent/kujiale_0003/visibility.json",
  "difficulty_counts": {"d1": 312, "d2": 348, "d3": 297}
}
```

`visibility` is preserved for §6.3 manifest-schema parity with CR (NPD runtime
does not consume it; only included when `visibility.json` exists in the scene
dir). All paths are relative to the manifest's directory at runtime (§10.0 #8
lock).

## Runtime usage

```bash
python SpatialGym_IsaacLab/scripts/evaluate.py \
  --task SpatialGym-NovelPathDiscovery-v0 --agent random --headless \
  env.manifest=SpatialGym_IsaacLab/assets/data/environmental/camera_relocalization/test_subset/manifest_npd_interioragent.json \
  env.difficulty=1 env.num_variations=4
```

NPD reuses the same `test_subset/` data tree as CR — no separate download.

## Performance

Per-scene phase-2: ~5–60s (depends on `n_eligible` after pre-filter; mostly
BFS + FOV union, no ray-casting). 13-scene test subset: ~5–10 min sequential.

## Expected stats (waypoint k=1 over 6 viz scenes + extrapolation)

| Metric | Value |
|---|---|
| Accept rate (eligible) | ~50% |
| Tier split | d1: 32% / d2: 35% / d3: 32% |
| L_demo mean | 9.8 / 12.1 / 15.4 by tier |
| FOV-IoU mean | 0.91 / 0.90 / 0.88 by tier |

See `tracker_demo_gen.md §v2` for the reference experiment (6 scenes,
6,623 ACCEPT pairs).
