# NPD Smoke Test Plan (pre-Phase-E gate)

> 目的：用 framework-canonical `scripts/evaluate.py` 运行 NPD 真 end-to-end smoke，
> 验证 `tracker_phaseCD_verification.md` 里 status=⚠ 的所有 runtime behaviors。
> 每个 smoke = `scripts/evaluate.py` 单次调用（mirror CR `doc/tasks/camera-relocalization.md` 模式）；
> batch wrapper 只是 3-dataset + HTML 的便利层，核心 path 100% 走 framework。
>
> Phase 流程: write plan → self-review → write batch scripts → user confirm → run.

---

## §0. Manifests + scope reminder

```
/tmp/phaseBend/data/manifest_npd_interioragent.json   # 2 scenes  (kujiale_0003 + _0035)
/tmp/phaseBend/data/manifest_npd_internscenes-gen.json # 7 scenes  (10038/12211/12277/12002/6007/6421/7209)
/tmp/phaseBend/data/manifest_npd_scenesmith.json       # 4 scenes  (scene_047/081/099/120)
```

NPD-specific (vs CR):
- **No `done` action** — auto-terminate on goal cell entry
- **`max_episode_steps` 是 per-pair `⌈0.85·L_demo⌉`** (not per-tier fixed)
- **OrchestratorCfg.max_turns 必须显式 `--max_turns 25`** (default 10, Opus B1 fix)
- **step 0 obs 含 K 张 demo keyframe** (K=8-22 per pair, vs CR 1 张 goal)
- **Multi-action sequence per turn** (K_MAX=5 tokens via `, ` / `，`)
- **`apply_forward_tensor(check_goal=True)`** = blocked-revert vs goal-stop partial-walk

---

## §1. Smoke S1 — Core lifecycle + truncation + auto-terminate

**Goal**: cover §B common checklist 4-9 + §C per-task checks 6-9, 14. **Minimum gate to declare C/D done**.

### Command
```bash
for d in 1 2 3; do
  python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
      --agent random --headless --max_turns 25 \
      env.difficulty=$d env.num_variations=2 env.num_repeats=2 \
      env.manifest=/tmp/phaseBend/data/manifest_npd_interioragent.json \
      env.camera_width=384 env.camera_height=384 \
      --save_trajectories --log_image_envs 4 --log_dir logs/npd-s1-d$d
done
```

K=2 × B=2 = 4 envs/d × 3 d = 12 episodes. interioragent only 2 scenes → K=2 fits.

### Look here
- `logs/npd-s1-d{1,2,3}/SpatialGym-NovelPathDiscovery-v0/random/run_*/`
  - `summary.json` — `success_rate`, `avg_turns`
  - `trajectories/{0..3}.jsonl` — per-env turn record
  - `images/env_{0..3}/turn_{000..NNN}/` — agent's visual obs per turn

### Expect (cross-ref verification doc tables)

| # | Expectation | How to check |
|---|---|---|
| B4 | State persists across turns; per-env state isolated | `jq '.turns[].extras.step_count' < traj_0.jsonl` — monotonic non-decrease |
| B5 / C9 | Truncation at `⌈0.85·L_demo⌉` per env | `jq '.turns | length' < traj_0.jsonl` vs `jq '.episode_info.per_env[0].max_step' summary.json` — last turn step_count ≤ max_step |
| B6 / C8 | Auto-terminate on goal entry (no `done`) | `jq '.success' < traj_0.jsonl` true ↔ last extras.step_count < max_step |
| B7 | Next obs after termination = new episode | NPD orchestrator auto-resets on terminate; episode_info refreshes |
| B9 | Trajectory log: per-turn record + summary has success_rate / avg_turns | `summary.json` exists with these keys |
| C6 | Reset writes K demo keyframes per env (variable K_count per pair) | `ls images/env_0/turn_000/` shows K=8-22 .png files |
| C7 | step 0 = K demo frames; turn ≥1 = single CURRENT view | `ls images/env_0/turn_001/` shows 1 .png |
| C14 | Variation repeats (B=2 here) share (init, goal) pair | env 0 and env 1 (both var_id=0) have same `episode_info.per_env[0].goal_pos == per_env[1].goal_pos` |
| D6 | `max_turns=25` flow into orchestrator | Trajectories with no success can hit ≤25 turns; no 10-turn truncation |
| D7 | Per-turn `extras` keys = `walked_cells / turn_count / step_count` | `jq '.turns[0].extras | keys' < traj_0.jsonl` |
| D8 | obs shape `(N, 23, H, W, 3) uint8` | First-turn image count = K+1 from `_get_observations`; VLMEnv slices to K only |

### Failure modes to watch
- ❌ "max_turns is 10" warning → `--max_turns 25` not propagated
- ❌ No images in `images/env_0/turn_000/` → K-pass demo render broken
- ❌ Truncation at step 25 not at `max_step` → DirectRLEnv `episode_length_s` not synced (B3 fix verify)
- ❌ Trajectory has < expected turn count → orchestrator early-stop bug
- ❌ `extras` keys missing → step_states emit broken
- ❌ Per-env state bleed → ToDo: also check `episode_info.per_env[i].goal_pos` is unique per env_idx for K>1

---

## §2. Smoke S2 — Multi-action sequence per turn

**Goal**: cover §D1 (multi-action chain), §D7 (per-turn step_count accumulation > 1).

### Command
```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent random --headless --max_turns 25 \
    env.difficulty=2 env.num_variations=2 env.num_repeats=4 \
    env.manifest=/tmp/phaseBend/data/manifest_npd_interioragent.json \
    env.camera_width=384 env.camera_height=384 \
    --save_trajectories --log_image_envs 4 --log_dir logs/npd-s2
```

K=2 × B=4 = 8 envs to maximize chance of multi-action chain (random sampler weighted 50% n=1, 33% n=2, 17% n=3).

### Expect

| # | Expectation | How to check |
|---|---|---|
| D1 | Sequence with 2-3 actions per turn observed | `jq '.turns[] | select(.extras.walked_cells > 1)' < traj.jsonl` returns ≥1 row |
| D7 | Per-turn step_count delta > 1 in some turn | step_count[turn+1] - step_count[turn] > 1 |
| C3 | format_observation feedback shows multiple comma-separated actions | `jq '.turns[1].observation_text' < traj.jsonl` includes "move_forward 2, turn_left" or similar |

### Failure modes
- ❌ All turns have walked_cells ≤ 1 → multi-action sequence not being executed (column loop in step_states broken)
- ❌ "Your last move was blocked" in feedback for unblocked turn → state confusion
- ❌ feedback shows only first action of sequence → format_executed bug

### Notes (NOT testable via random sampler — covered by unit tests)
- D2 full-width comma `，` — random sampler emits only `,`. Verified in `test_npd_parse.py A9`.
- D3 parse-fail → NOOP — random sampler emits valid syntax only. Verified in `test_npd_parse.py A11/A12/A13`.
- C2 `turn_X N` rejected — random sampler doesn't emit. Verified in `test_npd_parse.py A4-A6`.

---

## §3. Smoke S3 — Blocked + goal-entry partial-walk

**Goal**: §C3 blocked feedback; §C4 asymmetric semantics (blocked = revert; goal entry = partial walk).

### Command
```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent random --headless --max_turns 25 \
    env.difficulty=3 env.num_variations=2 env.num_repeats=4 \
    env.manifest=/tmp/phaseBend/data/manifest_npd_interioragent.json \
    env.camera_width=384 env.camera_height=384 \
    --save_trajectories --log_image_envs 8 --log_dir logs/npd-s3
```

d=3 (longest paths, more blocking opportunity); B=4 (8 envs total for higher hit rate of blocked + goal-entry).

### Expect

| # | Expectation | How to check |
|---|---|---|
| C3 | At least 1 blocked turn observed | `jq '.turns[] | select(.info.action_failed == true)' < traj.jsonl` |
| C4 (blocked-revert) | When blocked, `walked_cells == 0` (multi-step rollback) | `jq '.turns[] | select(.info.action_failed == true) | .extras.walked_cells'` — all 0 |
| C4 (partial walk on goal) | success episode last turn: `walked_cells < L_demo` (goal cell entry mid-action) | `jq '. | select(.success) | .turns[-1].extras.walked_cells'` should show partial step values |
| C5 | turn_left + turn_right round-trip observed via yaw_idx | inspect trajectory yaw progression (deferred — yaw not exposed at trajectory level) |
| C14 | env 0 vs env 1 (same var_id) `episode_info.per_env[0].goal_pos == per_env[1].goal_pos`, similarly env 2 vs env 3 | `jq '.episode_info.per_env[0:2] | map(.goal_pos)' summary.json` |

### Failure modes
- ❌ No blocked turns in 8 envs × ~5-10 turns each → check apply_forward_tensor `check_goal=True` impl
- ❌ blocked + walked_cells > 0 → revert broken
- ❌ Goal-success with walked_cells == 0 → goal-entry detection broken

---

## §4. Trajectory schema cross-audit (post S1-S3)

After all 3 smokes done, single batch sanity:

```bash
for f in logs/npd-s1-d1/*/random/run_*/trajectories/*.jsonl \
         logs/npd-s2/*/random/run_*/trajectories/*.jsonl \
         logs/npd-s3/*/random/run_*/trajectories/*.jsonl; do
  python3 -c "
import json, sys
for line in open('$f'):
    rec = json.loads(line)
    assert 'turns' in rec
    for t in rec['turns']:
        assert 'extras' in t
        for k in ('walked_cells', 'turn_count', 'step_count'):
            assert k in t['extras'], f'missing extras.$k in $f'
    assert 'episode_info' in rec
    for env in rec['episode_info']['per_env']:
        for k in ('goal_pos', 'L_opt', 'L_demo', 'max_step'):
            assert k in env, f'missing episode_info.$k in $f'
print('$f schema OK')
"
done
```

---

## §5. Smoke S4 — GPT-5.4 1-pair sanity (DEFERRED until S1-S3 green)

**Goal**: confirm VLM can handle multi-image turn 0 (K=8-22 images in 1 message).

### Command
```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent api --headless --max_turns 25 \
    env.difficulty=1 env.num_variations=1 env.num_repeats=1 \
    env.manifest=/tmp/phaseBend/data/manifest_npd_interioragent.json \
    env.camera_width=384 env.camera_height=384 \
    --save_trajectories --log_image_envs 1 --log_dir logs/npd-s4-gpt54 \
    agent.model=gpt-5.4
```

K=1 × B=1 = 1 env, 1 episode → minimal API cost (~$0.20-0.50 estimated).

### Expect
- API does NOT 400 (too many images per message) — turn-0 message sends successfully
- trajectory shows VLM generated a real response (not empty / not error)
- demo K images correctly attached to message (verify via API agent's request log if available)

### Failure modes
- ❌ API 400 "too many images" → need to truncate / re-design turn-0 message
- ❌ Token cost prohibitively high → re-evaluate B=4 scale for batch
- ❌ VLM responds randomly → check system_prompt comprehensibility

### Decision tree post-S4
- ✓ S4 succeeds → proceed to S5 batch GPT-5.4 K=2×B=1 per dataset
- ✗ S4 fails → debug: try lower K via demo subsample, or different VLM model, or split into multiple messages

---

## §6. Smoke S5 — GPT-5.4 K=2×B=1 batch per dataset (via `run_phaseE_gpt54_npd.sh`)

**Goal**: full Phase E smoke, mirror CR `run_phaseBend_gpt54.sh`. Produces HTML viewer for USER GATE 1.

(Defer command details until batch script written; structure mirrors CR.)

---

## §7. Self-review checklist (what could go wrong with this plan)

| ? | Risk | Mitigation |
|---|---|---|
| Q1 | interioragent K=2 limit — what if test_subset has only 2 scenes? | Confirmed: 2 scenes → K=2 max. Use K=2 across all smokes. Plan respects. |
| Q2 | Random sampler may not exercise multi-action chains (50% n=1) | Use B=4 in S2 (8 envs × ~10 turns = 80 sequence draws → ~40 multi-action) |
| Q3 | What if no env hits a blocked move in S3? | Use d=3 longest paths + B=4; if still no hits, may need manual probe (NOT a blocker since unit tests cover) |
| Q4 | Multi-difficulty smoke S1 d=1 might never block → no partial-walk observed | S3 with d=3 designed for that purpose. S1 focuses on lifecycle not blocked. |
| Q5 | Are images saved in image format we can inspect? | log_image_envs=N saves N envs' image .png. Yes inspectable. |
| Q6 | Trajectory log_image_envs limit might miss interesting envs | Use 4-8 (all envs in our K×B), prevents disk explosion |
| Q7 | `--max_turns 25` will Hydra accept it as CLI arg? | Yes — evaluate.py uses argparse for `--max_turns`, not Hydra |
| Q8 | env_cfg overrides need `env.X=Y` form (Hydra) — check syntax | Used throughout, verified per CR doc pattern |
| Q9 | log_dir `logs/npd-s1-d1/` vs auto-generated run_*/ subdir nesting | Match CR pattern: `logs/<task>-<smoke>` → orchestrator creates run_<timestamp> under it |
| Q10 | Will dataset_type filter properly raise on mixed manifest? | Tested by ext path — manifest_npd_<DS>.json is single-dataset, won't trigger. C11 raise path is verified by code review only this round. |
| Q11 | What if any pair K_count > 22? defensive raise | Offline-scanned 27,921 pairs, max K=17 < 22. Won't fire. Smoke would catch regression. |
| Q12 | RandomProxyAgent + orchestrator interaction during NPD K-image turn 0 | Image count = K_count from `_demo_K_count` — orchestrator reads `vlm_obs["image"]` which is list[list[np.ndarray]] from `_extract_images`. Standard pipeline. |
| Q13 | Does NPD env's `__init__` actually get called via gym.make? | Yes — `gym.make("SpatialGym-NovelPathDiscovery-v0", cfg=...)` triggers full env init via gym registry; `__init__` runs configure_lighting + preload_variations |

---

## §8. Batch wrapper scripts to write (after plan approval)

### Script 1: `tests_jingwen/novel_path_discovery/run_phaseE_random_npd.sh`

Mirror CR `run_phaseBend_gpt54.sh` shape. Difference:
- Loops 3 datasets (interioragent / internscenes-gen / scenesmith)
- `--agent random` (no API cost)
- `K=2 × B=2` per dataset (NPD-balanced — 2 scenes interioragent constrains K to 2)
- `--max_turns 25` (NPD lock)
- 3 evaluate.py invocations + `generate_eval_website.py` + `build_eval_index.py`
- Output: `logs/random_eval_npd_<stamp>/`

### Script 2: `tests_jingwen/novel_path_discovery/run_phaseE_gpt54_npd.sh`

Mirror CR `run_phaseBend_gpt54.sh` 1:1. Difference:
- Task: `SpatialGym-NovelPathDiscovery-v0`
- `--max_turns 25`
- `K=2 × B=1` (lower B for API cost)
- Output: `logs/gpt54_eval_npd_<stamp>/`

---

## §9. Execution sequence (post plan approval)

| # | Step | Cost | Owner |
|---|---|---|---|
| 1 | Write `run_phaseE_random_npd.sh` + `run_phaseE_gpt54_npd.sh` (~40 LOC each, mirror CR template) | 15 min | me |
| 2 | User review scripts | — | user |
| 3 | Run S1 manually (3 commands, ~3-5 min wall each) | ~15 min | me |
| 4 | Verify S1 outputs against expectation table | 5 min | me |
| 5 | Run S2 (~5 min) | 5 min | me |
| 6 | Verify S2 | 3 min | me |
| 7 | Run S3 (~5 min) | 5 min | me |
| 8 | Verify S3 | 5 min | me |
| 9 | §4 trajectory schema audit | 2 min | me |
| 10 | Report S1-S3 results to user — **C/D verified gate** | — | me + user |
| 11 | (If S1-S3 green) Run S4 GPT-5.4 1-pair sanity | ~5-15 min + $0.50 | me |
| 12 | (If S4 green) `run_phaseE_random_npd.sh` batch + HTML | ~15 min | me |
| 13 | (If S4 green) `run_phaseE_gpt54_npd.sh` batch + HTML | ~30-60 min + $5-15 API | me |
| 14 | Show user 2 HTMLs (random eval + GPT eval) | — | me |
| 15 | USER GATE 1 → if approved, write `doc/tasks/novel-path-discovery.md` (Phase E delivery) | 30 min | me |

→ Total ~3-4 hr including GPT-5.4 batches; ~30 min for random-only smoke gate.
