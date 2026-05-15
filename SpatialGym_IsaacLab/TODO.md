# SpatialGym TODO

Living checklist for asset hygiene and task-level functional verification.

---

## 1. Assets

### 1.1 Download — verify pre-built figural pack

Run from the **`spatial_gym` conda env** (or via `bash setup_isaac.sh assets`):

```bash
bash SpatialGym_IsaacLab/assets/download.sh
```

The pre-built figural pack on HuggingFace is expected to ship with a `manifest.json` already
included — no local generation step is needed. Verify the bundled manifest is present and well-formed:

- [ ] `assets/data/figural/manifest.json` exists and is non-empty
- [ ] Per-archive subdirs exist (`random_shapes_usd/`, `select_objects/`, …)
- [ ] USD count per subdir matches the script's printout (no `0` rows)
- [ ] Spot-check geometry per subdir: `python tests/inspect_usd.py assets/data/figural/<subdir>/` reports plausible bbox + Z up-axis (batch mode prints a pass/fail summary)
- [ ] Open one USD per subdir in `usdview` or Isaac Sim — geometry visible

### 1.2 Asset generation — sanity commands

Generate locally (run **outside** Isaac Sim env — usd-core conflicts):

| Type | Output | Smoke command |
|---|---|---|
| `clevr` | `assets/data/clevr_objects/` | `python assets/utils/generate_asset.py clevr -o assets/data/clevr_objects -n 10 -d 1 2 3 --manifest` |
| `random_blocks` | `assets/data/random_shapes/` | `python assets/utils/generate_asset.py random_blocks -o assets/data/random_shapes -n 10 -d 1 --manifest` |
| `spatial_relation` | `assets/data/spatial_relation/` | `python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 10` |
| `voxelize` (single) | `voxel.usd` | `python assets/utils/generate_asset.py voxelize --input assets/data/figural/random_shapes/<name>.usd --output voxel.usd --resolution 32` |
| `voxelize` (batch) | `voxels/` | `python assets/utils/generate_asset.py voxelize --input assets/data/figural/objaverse++/ --output assets/data/figural/objaverse++_voxels/ --workers 4` |

Inputs come from the HuggingFace pack downloaded by §1.1 (`random_shapes/`,
`objaverse++/`); pick any `*.usd` for the single-file form, or a whole subdir
for the batch form.

For each generator, verify:

- [ ] Output USDs open in `usdview` without errors
- [ ] `manifest.json` (when emitted) has expected `objects` / task-specific keys
- [ ] `--seed` reproduces identical USDs on re-run
- [ ] When `-d` lists multiple difficulties, `clevr` / `random_blocks` produce a
      file count per difficulty equal to `floor(n / |d|)` (with the remainder
      assigned to the first listed difficulty) — see `even_difficulties` in
      `assets/utils/generators/common.py`
- [ ] For voxel USDs: `python tests/inspect_usd.py <usd-or-dir> --check-voxel` reports all checks `[OK]` (works on a single file or a whole directory in parallel)

### 1.3 HuggingFace upload checklist

Before pushing a new or updated archive to `spatialgym/assets`:

- [ ] Archive includes a valid `manifest.json` co-located with the USD files
- [ ] Run `inspect_usd.py` on the full subdir — all files must pass (Z-up, SI metres,
      `/Root` Xform, bbox centred at origin, size within bounds, no embedded lights/cameras/rigid bodies):
- [ ] Once all archives ship with bundled manifests: drop `generate_manifest` from
      `assets/download.sh` (lines 18 / 35–40) and delete `assets/utils/generate_manifest.py`

**`random_blocks` — difficulty design (mental rotation):**

Block count alone is a weak signal — spatial-cognition literature flags
**compactness** and **symmetry** as dominant: chain shapes give landmark
"arms" that anchor orientation; compact / mirror-symmetric shapes collapse
rotation cues. Current frontier expansion is unbiased ⇒ d=3 (8) often easier
than d=1 (4 compact).

- [ ] Bias frontier choice by distance-to-centroid; ramp compactness per difficulty.
- [ ] Reject rotation-symmetric shapes (24-rotation orbit collapse) so every sample has unambiguous ground truth.

### 1.4 Camera relocalization — preprocess + manifest

Run **outside** the Isaac Sim env (uses `usd-core`/`pxr`):

```bash
cd SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/
./run_preprocess.sh /path/to/test_subset --scene-workers 4
./run_preprocess.sh /path/to/test_subset --dataset-type internscenes-gen --force
```

- [ ] Per-scene outputs exist: `walkable_cells.json`, `visibility.json`,
      `fov_cells.json`, `pair_candidates.json`, `camera_relocalization/pairs.json`,
      `walkable_grid.png`
- [ ] Top-level manifests written next to the data dir: `manifest.json` plus one
      per dataset (`manifest_{interioragent,internscenes-gen,scenesmith}.json`)
- [ ] Each manifest entry has `id`, `usd`, `dataset_type`, `walkable_cells`,
      `pairs`, `difficulty_counts={d1, d2, d3}`; `visibility` optional. **All
      entry paths relative to the manifest dir.**
- [ ] `<scene>/camera_relocalization/pairs.json::pairs[*].tier` ∈ {1, 2, 3}
      after the joint `(d_range, len_range)` filter in
      `constants.DIFFICULTY_CONSTRAINTS` — pairs matching no tier are dropped
- [ ] `walkable_cells.json::components` has ≥ 1 connected component;
      `room_cells` ⊆ `cells`; `step` matches `--grid-step`
- [ ] `visibility.json::states` and `W_sums` both length `n_states`;
      `overlap` keys are `"i,j"` strings with `i < j`
- [ ] Mixed-dataset top-level `manifest.json` is informational only — runtime must
      use a per-dataset manifest (env raises on mixed `dataset_type`)
- [ ] `--min-d1 / --min-d2 / --min-d3` filters drop scenes lacking enough pairs
      at that tier; `--force` re-runs even when outputs already exist

---

## 2. Functional verification — tasks

### 2.0 Common per-task checklist

Run for each task (random agent, then API agent, K=2 B=4):

```bash
python scripts/evaluate.py --task <GYM_ID> --agent random --headless \
    env.num_variations=2 env.num_repeats=4 \
    --save_trajectories --log_image_envs 2 --log_dir logs/_smoke
```

Or invoke the smoke harness for a quicker pass (no API agent, 5 random steps):

```bash
bash tests/run_smoke.sh                    # all four figural tasks
bash tests/run_smoke.sh MentalRotation     # one task
```

- [ ] Action set matches `constants.ACTIONS` (NOOP **not** in `action_set` — auto-prepended by `BaseVLMEnv` at index 0)
- [ ] `parse_action` returns `{"action": None}` for malformed text and base falls back to NOOP
- [ ] `parse_action` accepts every documented syntax (positive / negative / no-arg variants)
- [ ] Multi-turn behaviour: state persists across steps; per-env actions don't bleed into other envs
- [ ] Truncation: when no env says `done`, every env truncates exactly at `max_episode_steps`
- [ ] Early termination: when an env says `done`, that env terminates and is auto-reset; other envs continue undisturbed
- [ ] After termination, the next observation reflects the **new** episode (goal/options rerolled)
- [ ] `episode_info()` populates the expected per-env keys (length == `num_envs`)
- [ ] Trajectory log writes one record per turn; final summary contains `success_rate` and `avg_turns`

### 2.1 Mental Rotation — `SpatialGym-MentalRotation-v0`

```bash
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless \
    env.difficulty=2 env.num_variations=2 env.num_repeats=4
```

- [ ] `turntable / tilt / roll [N]` parses signed integer multipliers (default `+1`); negative & multi-step values land on the grid
- [ ] World-frame composition: applying `turntable 1` then `tilt 1` produces the same pose as applying them via `quat_mul(delta, current)` directly
- [ ] Reset captures **goal image** then renders **initial pose** (verify two distinct images saved at step 0)
- [ ] `env.random_goal=False` makes the goal exactly identity quaternion; success requires returning to identity
- [ ] `DIFFICULTY_RANGES[d]` matches `episode_info()['shortest_steps']` distribution (run K=8 and inspect)
- [ ] Repeats of the same variation share the **same** target + initial pose (B repeats produce identical `episode_info`)
- [ ] Truncation at `max_episode_steps=20` without `done` → `success=False`, no crash

### 2.2 Active Closure — `SpatialGym-ActiveClosure-v0`

```bash
python scripts/evaluate.py --task SpatialGym-ActiveClosure-v0 --agent random --headless \
    env.difficulty=2 env.manifest=assets/data/figural/manifest.json
```

- [ ] `view N` (1-6) switches viewpoint; out-of-range arg clamps to `[0, NUM_VIEWPOINTS-1]`
- [ ] `reveal` increases `get_visibility_pct(env_id)` monotonically; saturates at 100 %
- [ ] `done LETTER` records answer; success iff `LETTER` maps to `target_label_idx`
- [ ] Initial visibility ≈ `1 - removal_rate` per voxel; difficulty preset (1/2/3 → 40/60/80 %) applied at `__init__`
- [ ] Camera bottom view (`view 6`, `(0.001, 0, -1)`) renders cleanly (no up-axis degeneracy artefact)
- [ ] PointInstancer offset compensation: voxels appear at their env origin, **not** shifted by 2× origin
- [ ] Manifest meta requirement: every entry has `options: list[str]` and `answer_idx: int`. The env now raises `KeyError` on missing keys — confirm preprocessing pipeline produces these.
- [ ] On terminate, the next reset re-randomises hidden voxels per the env's RNG (B-repeats produce identical visibility pattern)

### 2.3 Perspective Taking — `SpatialGym-PerspectiveTaking-v0`

```bash
python scripts/evaluate.py --task SpatialGym-PerspectiveTaking-v0 --agent random --headless \
    env.difficulty=2 env.step_deg=30 env.manifest=<clevr manifest>
```

- [ ] `step_deg` validation: env raises if `step_deg` doesn't divide `360` or `MAX_ELEVATION_DEG=90`
- [ ] Azimuth wraps cyclically: `az +N` then `az -N` returns to the original cell
- [ ] Elevation rejects out-of-range: at `el_idx=0`, `el -1` is a no-op; `move_rejected` flag set in `info`
- [ ] At `el_idx==0`, the rendered camera uses `MIN_EL_OFFSET_DEG` (small positive tilt) — no floor-clipping artefacts
- [ ] Goal image captured at the **target** cell during reset; first step shows agent at a different cell within the difficulty range
- [ ] `episode_info()['shortest_steps']` = Manhattan(az, el) + 1 (the `done`); verify against initial agent ↔ target distance
- [ ] Success requires both `done` **and** exact grid match (`_viewpoint_match`)
- [ ] Repeats of the same variation share target + initial cell (RNG seed identical)
- [ ] `get_fail_prompt` is shown when parse fails; doesn't break multi-turn flow

### 2.4 Spatial Relation — `SpatialGym-SpatialRelation-v0`

```bash
python scripts/evaluate.py --task SpatialGym-SpatialRelation-v0 --agent random --headless \
    env.difficulty=2 env.grid_size=7 env.manifest=assets/data/figural/spatial_relation/manifest.json
```

- [ ] `place(<desc>, <cell>)` parses with whitespace tolerance: `place(red cube, D5)`, `place( red cube , d5 )` both succeed
- [ ] `match_target` does fuzzy match across `_descriptions` (case-insensitive, allows extra whitespace)
- [ ] `name_to_cell` rejects out-of-grid cells (e.g. `H9` on a 7×7 grid)
- [ ] Cell encoding round-trips: `col * grid_size + row` ↔ `(col, row)`
- [ ] Re-placing the same target updates the slot's pose and emits the right feedback
- [ ] Hidden slots (`tidx >= num_targets`) stay parked at `(0, 0, -10)` and never appear in renders
- [ ] Constraints generated from the goal layout are **all satisfiable** (sanity: place every target on its goal cell → all constraints `OK`)
- [ ] `done` with all constraints satisfied → `success=True`
- [ ] `done` with at least one constraint unsatisfied → `success=False`; per-constraint `OK / NOT satisfied` shown in the next obs (or final info)
- [ ] `DIFFICULTY_CONFIGS[d].max_episode_steps` overrides cfg `max_episode_steps` (verify by setting `difficulty=3`)
- [ ] `extract_constraints` honours `DIFFICULTY_TYPES[d]` allow-list (no out-of-set relation types)
- [ ] Background object positions read from manifest meta (length matches `num_bgs`)

### 2.5 Camera Relocalization — `SpatialGym-CameraRelocalization-v0`

```bash
python scripts/evaluate.py --task SpatialGym-CameraRelocalization-v0 --agent random --headless \
    env.difficulty=1 env.num_variations=2 env.num_repeats=2 \
    env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_interioragent.json
```

- [ ] `move_forward [N]` / `turn_left` / `turn_right` / `turn_back` / `done` parse via
      `ACTION_RE` (case-insensitive; multiplier on `move_forward` is unsigned, defaults to 1)
- [ ] Move blocked by adjacency → env stays in place; `_move_blocked=True` produces
      `"Your last move was blocked."` prefix in the next obs
- [ ] All-or-nothing multi-step: `move_forward 3` reverts to the original cell if any
      sub-step is blocked (`apply_forward_tensor`)
- [ ] 4 cardinal yaws: `turn_left` then `turn_right` round-trips; `turn_back` flips by 180°
- [ ] Reset captures GOAL viewpoint then renders INIT pose — step 0 obs has both
      `[goal, current]`; subsequent turns expose only `current`
- [ ] `done` terminates immediately; success iff `pos_idx == goal_pos_idx` AND
      `yaw_idx == goal_yaw_idx`; `_done_requested` accumulates so a stray `done` ends the episode
- [ ] `DIFFICULTY_MAX_STEPS[d]` (15 / 20 / 30) overrides cfg `max_episode_steps` post
      Hydra overrides (verify via `episode_length_buf` truncation point)
- [ ] Manifest must be single-dataset — env raises on mixed `dataset_type`; use the
      per-dataset manifests emitted by `run_preprocess.sh`
- [ ] Manifest entries missing `difficulty_counts`, or with `d{difficulty} <= 0`,
      raise on init
- [ ] `episode_info()['per_env']` populates `goal_pos`, `goal_yaw_idx`, `bfs_distance`,
      `fov_iou` (length == `num_envs`); `fov_iou` is filled at terminate/truncate via
      `VisibilityData.score`, defaulting to 0 when `visibility.json` is absent
- [ ] Repeats of the same variation share the (init, goal) pair (per-variation seed
      via `derive_seed(seed, "pose", var_id)`)
- [ ] Lighting matches `dataset_type`: `interioragent` uses scene's own lights only;
      `internscenes-gen` adds dome + distant; `scenesmith` adds dome + per-env point
