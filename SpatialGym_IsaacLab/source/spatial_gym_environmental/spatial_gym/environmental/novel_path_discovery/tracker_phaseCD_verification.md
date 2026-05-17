# Phase C/D Verification — NPD requirements aggregation + impl audit

> Pre-Phase-E gate doc. Aggregates ALL NPD-relevant requirements from:
> - `TODO.md §2.0` (common per-task checklist) + `§2.x` pattern (CR's §2.5 as mirror)
> - `assets.md §4` (CR preprocess checklist, NPD analogue)
> - `tracker_implementation_notes.md §1-§9` (NPD-specific locked invariants)
> - `tracker_restructure_preprocess.md §9` (post-restructure checklist)
>
> Each line: spec source → current impl status → smoke command (when applicable).
> Goal: before writing `doc/tasks/novel-path-discovery.md` (final delivery),
> verify Phase C/D impl actually satisfies every requirement.

---

## A. Asset / preprocess pipeline (mirror `assets.md §4` / `TODO.md §1.4` for CR)

| # | Requirement | Source | Status | Verify command / file |
|---|---|---|---|---|
| A1 | Run `assets/utils/generators/environmental/novel_path_discovery/run_preprocess.sh` outside Isaac Sim env | §1.4 mirror | ✅ | shell script exists + uses conda spatial_gym; 13-scene rerun verified (4:32 wall post-v1.5) |
| A2 | Per-scene outputs: `walkable_cells.json`, `visibility.json`, `fov_cells.json`, `pair_candidates.json`, `novel_path_discovery/pairs.json`, `walkable_grid.png` | §1.4 mirror | ✅ verify | `ls /tmp/phaseBend/data/*/*/novel_path_discovery/pairs.json` (13 of them) |
| A3 | Top-level: `manifest_npd.json` + 3 per-dataset (`manifest_npd_{interioragent,internscenes-gen,scenesmith}.json`) | §1.4 mirror | ✅ | `ls /tmp/phaseBend/data/manifest_npd*.json` → 4 files |
| A4 | Each manifest entry has `id`, `usd`, `dataset_type`, `walkable_cells`, `pairs`, `difficulty_counts={d1,d2,d3}`; `visibility` optional; all paths relative | §1.4 mirror | ✅ | Codex round 3 H1 fix added `visibility` field; tracker §6.3 schema match |
| A5 | `<scene>/novel_path_discovery/pairs.json::pairs[*].tier ∈ {1, 2, 3}` per locked thresholds | §1.4 mirror | ✅ | 13/15.5 thresholds (post-restructure sweep); aggregate 35.0/33.9/31.1% (max-gap 2.2%) |
| A6 | `walkable_cells.json::components` has ≥ 1 CC; `room_cells ⊆ cells`; step matches `--grid-step` | §1.4 mirror | ✅ | Phase A reused walkable_grid; no NPD changes |
| A7 | `visibility.json::states / W_sums` length = `n_states`; `overlap` keys `"i,j"` i<j | §1.4 mirror | ✅ | phase-1 unchanged; restructure kept full-yaw schema |
| A8 | `pair_candidates.json` adds `valid_state_indices` + `config.omni_vis_threshold` + `stats.n_valid_*` (restructure) | restructure §6.3 | ✅ | verified post-rerun |
| A9 | Mixed-dataset top-level manifest informational only; runtime requires per-dataset | §1.4 mirror | ⚠ | NPD env raises on mixed `dataset_type` (mirror CR); not yet smoke-tested but code path exists |
| A10 | `--min-d1/d2/d3` filters work | §1.4 mirror | ⚠ | CLI flag in `generate_npd_manifest.py`; not smoke-tested |

## B. §2.0 common per-task checklist

| # | Requirement | Source | Status | NPD-specific note |
|---|---|---|---|---|
| B1 | Action set matches `constants.ACTIONS`; NOOP not in `action_set` (auto-prepended) | §2.0 | ✅ | `ACTIONS = ("move_forward", "turn_left", "turn_right", "turn_back")` ; no `done`; `ACT_IDX` from `make_act_idx` |
| B2 | `parse_action` returns `{"action": None}` on malformed → NOOP fallback | §2.0 | ✅ | `_parse_sequence` returns None; base `_text_to_tensor` NOOP-row falls through |
| B3 | `parse_action` accepts every documented syntax | §2.0 | ✅ | sequence parse with K ≤ K_MAX, full-width comma, multi-action; **NPD strict: only move_forward accepts mult** |
| B4 | Multi-turn: state persists; per-env actions don't bleed | §2.0 | ⚠ | code structure correct; **needs smoke run** |
| B5 | Truncation: every env truncates exactly at `max_episode_steps` when no `done` | §2.0 | ⚠ ADAPTED | NPD has **no `done` action**; truncation is `_step_count >= _max_step` per-pair `⌈0.85·L_demo⌉`; needs smoke verify |
| B6 | Early termination: env says `done` → terminates; others continue | §2.0 | ⚠ ADAPTED | NPD: no `done`; auto-terminate on **goal cell entry** (`_goal_entered`); orchestrator handles auto-reset same as CR |
| B7 | After termination, next obs reflects new episode | §2.0 | ⚠ | needs smoke |
| B8 | `episode_info()` populates per-env keys, length == `num_envs` | §2.0 | ✅ | emits `goal_pos / goal_yaw_idx / L_opt / L_demo / max_step` per env; verified in code |
| B9 | Trajectory log: one record per turn; summary has `success_rate + avg_turns` | §2.0 | ⚠ | needs smoke; framework-level (orchestrator) |

## C. §2.5 CR-mirror NPD-specific checks (will become §2.6 in TODO.md)

| # | Requirement | Source | Status | NPD-specific behavior |
|---|---|---|---|---|
| C1 | `move_forward [N]` / `turn_left` / `turn_right` / `turn_back` parse via `ACTION_RE`; case-insensitive; mult unsigned default 1 | §2.5 mirror | ✅ | `ACTION_RE` lock-checked; test_npd_parse.py 13 case |
| C2 | **NPD-only**: multiplier on `turn_*` rejected (`turn_left 3` → None) | Opus M1 lock | ✅ | test_npd_parse.py A4-A6 |
| C3 | Move blocked → env stays put; feedback `"This turn executed: …. Failed: …"` (NPD format §4a) | §2.5 mirror | ⚠ | `_parse_sequence` + `format_executed` + `action_failed` flag; needs smoke |
| C4 | **NPD-asymmetric**: blocked = all-or-nothing revert; goal-entry = **partial-walk** (mid-step cell entry counted as walked) | §4.2 lock | ✅ | `apply_forward_tensor(check_goal=True, goal_pos=...)` extension; `test_apply_forward_parity.py` G1-G5 ; needs runtime smoke too |
| C5 | 4 cardinal yaws round-trip; `turn_back` = 180° | §2.5 mirror | ✅ | `_yaw_idx % 4` arithmetic; needs runtime smoke |
| C6 | Reset: **K-pass demo keyframes** (NPD-specific, vs CR's 2-pass goal+init) | §4.6 lock | ✅ | `_reset_idx` K-pass loop; `_demo_images (N, K_MAX_KEYFRAMES=22, H, W, 3) uint8`; needs smoke (visual) |
| C7 | step 0 obs: K demo keyframes (K_count per pair); turn ≥1: single CURRENT view | §4.7 lock | ✅ | `_extract_images` step-dependent slice; needs smoke |
| C8 | **NPD has NO `done` action**; auto-terminate on goal cell entry | §4.1 lock | ✅ | `_goal_entered` latched flag; `_get_dones` returns `terminated = _goal_entered` |
| C9 | `max_episode_steps` per-pair = `⌈0.85 · L_demo⌉` (NOT per-tier fixed like CR) | §4.1 lock | ✅ | `_reset_idx` writes `self._max_step[i]`; needs smoke verify truncation point |
| C10 | **Cfg `episode_length_s` synced** to `max_episode_steps × decimation × sim.dt` (B3 fix mirror CR pattern) | Opus B3 | ✅ | `env.__init__` line `cfg.episode_length_s = ...` |
| C11 | Manifest single-dataset; mixed `dataset_type` → env raises | §2.5 mirror | ✅ | `NovelPathDiscoveryEnv.__init__` raises (verified in code) |
| C12 | Manifest entries missing `difficulty_counts` or `d{difficulty}<=0` raise on init | §2.5 mirror | ✅ | `select_and_flatten_assets` filter_fn checks |
| C13 | `episode_info()['per_env']` includes `goal_pos`, `goal_yaw_idx`, `L_opt`, `L_demo`, `max_step` | §2.5 mirror | ✅ | code verified; metrics consume L_opt + L_demo |
| C14 | Repeats of same variation share (init, goal) pair (per-variation seed) | §2.5 mirror | ✅ | `make_per_env_torch_generators` keyed by variation_id; needs smoke |
| C15 | Lighting per `dataset_type`: interioragent native; internscenes-gen + dome+distant; scenesmith + dome+per-env point | §2.5 mirror | ✅ | `configure_lighting` reuses Phase A util |

## D. NPD-specific NEW behaviors (no CR analogue)

| # | Requirement | Source | Status | Verify |
|---|---|---|---|---|
| D1 | Multi-action sequence per turn (K ≤ K_MAX token chain via `, ` / `，`) | §4.3 lock | ✅ | `_parse_sequence` test 16 case + `step_states` column loop |
| D2 | Full-width comma `，` (U+FF0C) supported | §10.1 step 14 | ✅ | constants.py `TOKEN_SEP_RE = re.compile(r"[,，]")`; test A9 |
| D3 | Sequence parse-fail → whole turn NOOP (all-or-nothing) | §4.3 | ✅ | _parse_sequence returns None → base NOOP row |
| D4 | Goal-entry partial-walk: `move_forward 5` walked 3 cells if 3rd cell == goal | §4.2 | ✅ | apply_forward_tensor `check_goal=True`; test_apply_forward_parity G1-G5 |
| D5 | Metric: `score = success × (L_opt/used_steps) × 1/(1 + α·(turn_count − 1))` with α=0.05 | §A'' lock | ✅ | metrics.py formula match; `turn_count` from extras (Opus H1 fix) |
| D6 | `OrchestratorCfg.max_turns = 25` (framework default 10; NPD overrides via `--max_turns 25`) | §4.5 + Opus B1 | ✅ + ⚠ doc | `task_settings()` emit `expected_orchestrator_max_turns: 25` (Opus B1 fix); **Phase E doc must hard-code 25 in smoke commands** |
| D7 | `_step_info["extras"]` populates `walked_cells / turn_count / step_count` per turn | §4.3 | ✅ | step_states emits; format_observation + metric consume |
| D8 | `_get_observations` shape `(N, K_MAX_KEYFRAMES + 1, H, W, 3) uint8` = `(N, 23, …)` | §4.7 | ✅ | `K_MAX_KEYFRAMES=22` (bumped from 16 in Opus B2 for theoretical worst-case `L_demo+1`) |
| D9 | `K_count > K_MAX_KEYFRAMES` → `RuntimeError` (no silent clip) | Opus B2 | ✅ | `_reset_idx` defensive raise; **27,921 pairs offline-scanned, max K=17 < 22** |
| D10 | `parse_action` side-effect `_last_sequence[env_idx]` exactly once per env per step | Opus H4 | ✅ | docstring + `IMPLICIT CONTRACT` block in VLMEnv `__init__` |

## E. Restructure (post-Phase-D Opus round 4 + user feedback) checks

| # | Requirement | Source | Status |
|---|---|---|---|
| E1 | Phase-1 (`precompute_state_graph.py`) does `omni_vis ≥ 150` + `best_yaw_for_pos` filter | restructure §2 | ✅ |
| E2 | `pair_candidates.json` adds `valid_state_indices` + `config.omni_vis_threshold` | restructure §2.3 | ✅ |
| E3 | CR phase-2 simplified — removed omni_vis/best_yaw block (~30 lines) | restructure §3 | ✅ |
| E4 | NPD phase-2 unchanged code-wise; pair pool 327K → 13K (24× drop) | restructure §4 | ✅ |
| E5 | CR aggregate 42,501 → 41,293 pairs (-2.8%, by design from symmetric init filter) | restructure §6.1 | ✅ |
| E6 | NPD threshold re-locked 12.5/15.5 → **13/15.5** (sweep on 13K corpus, max-gap 2.2%) | restructure §6.2 | ✅ |

## F. Tests / parity (audit credibility per §10.0 #9)

| # | Test file | Cases | Status |
|---|---|---|---|
| F1 | `tests_jingwen/novel_path_discovery/test_npd_parse.py` | A 13 grammar + B 6 format_executed + C 3 metric source + D 2 keyframe bound = 24 | ✅ 24/24 pass standalone (verified post v1.5) |
| F2 | `tests_jingwen/test_apply_forward_parity.py` | C1-C14 (default check_goal=False) + G1-G5 (check_goal=True) = 19 | ✅ 19/19 pass standalone |

## G. Smoke commands the senior expects to run (TODO.md §2.0 + mirror §2.5)

⚠ **NONE YET RUN — these are the verification we need to do before final delivery**.
NPD-specific smoke commands (one per behavior block, per `doc/tasks/camera-relocalization.md` pattern):

### G1. Random K=2×B=1 per difficulty — env path end-to-end + max_step / auto-terminate

```bash
for d in 1 2 3; do
  python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
      --agent random --headless --max_turns 25 \
      env.difficulty=$d env.num_variations=2 env.num_repeats=1 \
      env.manifest=/tmp/phaseBend/data/manifest_npd_interioragent.json \
      --save_trajectories --log_image_envs 2 --log_dir logs/npd-smoke-d$d
done
```

**Expect**:
- B4 / B5 / B6 / B7 / B9 / C6 / C7 / C8 / C9 / C14 / D6 / D7 all observable

### G2. Random K=4×B=2 — multi-action sequence + parse-fail

(focus on D1 / D2 / D3 — random sampler emits sequence with full-width comma occasionally; verify trajectory)

### G3. Random — blocked + goal-entry partial walk

Mirror CR §2 "blocked move + 多步全或无"; here also verify D4 partial-walk on goal entry.

### G4. GPT-5.4 1-pair sanity — confirm VLM handles K=10-22 image turn 0

```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent api --headless --max_turns 25 \
    env.difficulty=1 env.num_variations=1 env.num_repeats=1 \
    env.manifest=/tmp/phaseBend/data/manifest_npd_interioragent.json \
    --save_trajectories --log_image_envs 1 --log_dir logs/npd-gpt54-1pair \
    agent.model=gpt-5.4
```

**Expect**: VLM accepts multi-image message; trajectory.jsonl has correct K demo images at turn 0.

### G5. GPT-5.4 K=2×B=1 per dataset — batch via runner

Will only write `run_phaseE_gpt54_npd.sh` AFTER G4 confirms VLM handles K-image input.

## H. Current Phase C/D verification status — gaps

Marked ⚠ in tables above. Concrete gaps before claiming C/D done:

- **B4-B7, B9, C3, C5, C9, C14** (runtime behaviors) — NEVER smoke-tested end-to-end via `scripts/evaluate.py`. All have static code review pass + unit tests for parsing/path-shape/metric source, but **no live env execution**.
- **A9, A10** (manifest edge cases) — code paths exist, no smoke.
- **D6 doc requirement** — `expected_orchestrator_max_turns=25` task_settings field set, but Phase E doc / smoke commands not yet written (will hard-code `--max_turns 25`).

→ **Decision**: G1 (random smoke per difficulty) is the **minimum gate to declare Phase C/D done**. Until that smoke runs cleanly with all expected behaviors observed, we have NOT verified C/D end-to-end.

---

## Action plan (post this audit)

1. ✅ This doc (consolidated requirements + impl status)
2. **Run G1 smoke** (random K=2×B=1 per d=1/2/3 × interioragent) — verify B4-B7, B9, C3, C6-C9, C14
3. **Run G2 smoke** (random multi-action sequence) — verify D1-D3
4. **Run G3 smoke** (blocked + partial-walk) — verify C3-C4
5. **Cross-check trajectories.jsonl** has expected schema (turn_count, step_count, walked_cells in extras; success on goal)
6. **If all clean → C/D verified** → write `doc/tasks/novel-path-discovery.md` (Phase E delivery) including G1-G5 commands
7. Then proceed to GPT-5.4 G4-G5
