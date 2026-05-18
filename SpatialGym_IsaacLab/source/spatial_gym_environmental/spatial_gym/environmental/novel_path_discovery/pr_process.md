# PR staging plan — NPD + Phase A/B/C/D/E/F → `jingwen-clean`

> **Workflow reference**: [`memory:spatialgym_pr_workflow`](../../../../../../../../.claude/projects/-home-user/memory/spatialgym_pr_workflow.md) — `jingwen-clean` PR branch must be **single commit on top of origin/main**, via `git checkout jingwen-clean && git reset --hard origin/main` + `git checkout jingwen -- <paths>` + force-push.
> **Scope decision** (2026-05-18 chat): **don't PR CR FD-MC** — 学长 has merged FD/ID changes in his py-feature branch; CR FD-MC graph + gym register + FD-specific env additions stay out of this PR. Senior will re-apply turn_back removal + omni/best-yaw init filter on his side.
> **Phase G CR FD-MC was done in `jingwen` branch** (`SpatialGym-CameraRelocalization-FD-MC-v0` registered + 4 recipe smoke + GPT-5.4 eval + viz folder) but **stays in `jingwen` only**, NOT cherry-picked into `jingwen-clean`. NPD FD-MC was never implemented (deferred), nothing to skip there.

---

## What this PR delivers (Phase A → F + part of E)

| Phase | Deliverable | Cherry-pick scope |
|---|---|---|
| **Phase A** | Shared `environmental/` constants + utils refactor | `source/spatial_gym_environmental/spatial_gym/environmental/{constants.py, utils/}` |
| **Phase B** | Preprocess pipeline restructure (shared phase-1 + per-task phase-2) | `assets/utils/generators/environmental/{precompute_state_graph.py, walkable_grid/, camera_relocalization/, novel_path_discovery/}` |
| **Phase C/D** | NPD env + preprocess implementation | `source/.../environmental/novel_path_discovery/` (selected files, see exclusions) |
| **Phase E/F** | Doc ticks + viz folders + tasks/novel-path-discovery.md | `doc/` (selected) |

---

## Step-by-step (run from `/home/user/jingwen/SpatialGym/`)

### Step 0 — Make sure `jingwen` is clean + senior has merged FD/ID

```bash
# In jingwen branch:
git status                 # working tree clean
git log --oneline -5       # last 5 commits

# Confirm senior's FD/ID changes are in origin/main BEFORE running step 1:
git fetch origin
git log origin/main --oneline -10
# Look for senior's FD-MC + ID commits — if not yet merged, WAIT.
```

### Step 1 — Reset `jingwen-clean` to origin/main

```bash
git checkout jingwen-clean
git reset --hard origin/main
```

### Step 2 — Cherry-pick PR-bound paths from `jingwen`

**Each `git checkout jingwen -- <path>` is one command** (per memory `spatialgym_pr_workflow`).

```bash
# --- Phase A: shared environmental layer ---
git checkout jingwen -- SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/constants.py
git checkout jingwen -- SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/utils/

# --- Phase B: preprocess restructure ---
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/generators/environmental/precompute_state_graph.py
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/generators/environmental/walkable_grid/
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/generators/environmental/README.md
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/generators/environmental/novel_path_discovery/

# --- Phase A/B: CR env files (Phase A refactor; FD-MC bits cleaned in Step 3-4) ---
git checkout jingwen -- SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/

# --- Phase C/D: NPD env implementation ---
git checkout jingwen -- SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/

# --- Phase A package re-export (env-level __init__.py if Phase A touched it) ---
git checkout jingwen -- SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/__init__.py

# --- Phase E/F doc + visualizations ---
git checkout jingwen -- SpatialGym_IsaacLab/doc/
```

### Step 3 — Surgical cleanup (FD-MC + jingwen-only files)

After cherry-pick, working tree has FD-MC + jingwen-internal-notes files that should NOT ship. Delete them:

```bash
cd SpatialGym_IsaacLab

# 1. CR FD-MC graph (senior's version on main; ours stays in jingwen only)
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/camera_relocalization_graph.py

# 2. CR jingwen-only review / comment / impact files (per memory workflow step #4)
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/pr_comment*.txt
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/pr_comments_*.txt
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/pr_review_*.txt
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/pr_main_update.txt
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/main_branch_update_impact.md

# 3. NPD jingwen-internal design notes / tracker files / this pr_process.md
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/tracker*.md
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/current.md
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/description.md
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/discussion.md
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/feedback.md
git rm -f source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/pr_process.md

# 4. (Visualization folder) — decision:
#    fd-camera-relocalization/ contains OUR CR FD-MC eval artifacts. Senior may want
#    to swap in his own. SAFE DEFAULT: keep (assignment delivery; useful eval methodology).
#    If senior wants clean slate:
#       git rm -rf doc/visualizations/fd-camera-relocalization/
```

### Step 4 — Revert CR FD-MC code additions in `camera_relocalization/__init__.py` + `camera_relocalization_env.py` + `utils/scene.py`

These files have **Phase A refactor changes** (keep) **+ CR FD-MC additions** (revert).

**A. `camera_relocalization/__init__.py`** — drop the FD-MC `gym.register` block. Two options:

Option 1 (easy, if senior's origin/main already has his FD-MC register):
```bash
git checkout origin/main -- source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/__init__.py
```

Option 2 (manual edit if senior's version is structurally different):
```bash
# Open the file, remove the second gym.register(...) block (FD-MC v0).
# Keep only the base "SpatialGym-CameraRelocalization-v0" register.
```

**B. `camera_relocalization_env.py`** — Phase A refactor (import path shifts) keep; FD-MC additions (`_valid_states` dict + `variation_valid_states` property + `load_valid_states` import) revert.

```bash
# Inspect the diff:
git diff origin/main HEAD -- source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/camera_relocalization_env.py

# If senior's origin/main already has `_valid_states` infrastructure → no diff to remove. Else
# manually edit and delete:
#   - `load_valid_states` from the `spatial_gym.environmental.utils.scene` import
#   - `self._valid_states: dict[int, list[tuple[int,int,int]]] = {}` in `__init__`
#   - `self._valid_states[var_id] = load_valid_states(entry, manifest_dir)` in `_preload_variations`
#   - The `variation_valid_states` property block
```

**C. `environmental/utils/scene.py`** — `load_valid_states` util has only 1 caller (CR env's `_preload_variations`, which Step 4-B reverts). After Step 4-B, it's dead code. Senior's `origin/main` doesn't have it (our addition). **Always revert to origin/main:**

```bash
git checkout origin/main -- source/spatial_gym_environmental/spatial_gym/environmental/utils/scene.py
```

This drops both the function block (lines 139-161) and the 2-line mention in the module docstring (lines 15-16). If senior independently adds an equivalent helper in his FD-MC merge, that's his version.

### Step 5 — Sanity checks (per memory workflow step #5)

```bash
cd SpatialGym_IsaacLab

# (5a) Diff vs origin/main — these directories should have NO diff (senior's code unchanged):
git diff origin/main HEAD -- source/spatial_gym_core/ | wc -l                # expect 0
git diff origin/main HEAD -- source/spatial_gym_figural/ | wc -l             # expect 0
git diff origin/main HEAD -- scripts/ | wc -l                                # expect 0
git diff origin/main HEAD -- tests/ | wc -l                                  # expect 0

# (5b) tests_jingwen + Navigation MUST NOT be staged:
git diff --name-only origin/main HEAD | grep -E "tests_jingwen/|Navigation/" \
    && echo "FAIL — exclude these" || echo "PASS"

# (5c) No FD-MC graph or jingwen-internal docs in staged tree:
git diff --name-only origin/main HEAD | grep -E "camera_relocalization_graph\.py|pr_.*\.txt|tracker_.*\.md|main_branch_update_impact\.md|current\.md|discussion\.md|description\.md|feedback\.md|pr_process\.md" \
    && echo "FAIL — files should have been removed in Step 3-4" \
    || echo "PASS"

# (5d) namespace pkgutil.extend_path 3-line helpers MUST NOT be staged:
for f in source/spatial_gym_core/spatial_gym/__init__.py \
         source/spatial_gym_environmental/spatial_gym/__init__.py \
         source/spatial_gym_figural/spatial_gym/__init__.py; do
  git diff origin/main HEAD -- "$f" | grep -E "extend_path|pkgutil" \
      && echo "FAIL: $f" \
      || echo "PASS: $f"
done

# (5e) bake_scene_lighting MUST be absent:
git diff --name-only origin/main HEAD | grep -i "bake_scene_lighting" \
    && echo "FAIL" || echo "PASS"

# (5f) Quick file-count summary:
git diff --stat origin/main HEAD | tail -30
```

### Step 6 — Commit + push

```bash
git add -A
git commit -m "NPD task implementation + Phase A/B shared env refactor + preprocess + viz/docs

- Phase A: shared environmental/ constants + utils (navigation + scene) extracted from CR
- Phase B: preprocess pipeline restructure (shared phase-1 + per-task phase-2; manifest
  schema rename difficulty_scores->pairs, len->L_opt, paths relative)
- Phase C/D: novel_path_discovery env + preprocess (waypoint k=1 demo, F1 d_score 13/15.5
  threshold, max_step=ceil(0.85*L_demo), multi-action sequence per turn, no done action)
- Phase E/F: doc/tasks/novel-path-discovery.md + viz folders (cr-preprocess,
  npd-preprocess, camera-relocalization, novel-path-discovery, fd-camera-relocalization)
  + assignment + pending-tasks ticks

CR FD-MC implementation stays in jingwen branch — senior is merging his FD/ID changes
separately. Init-pose omni/best-yaw filter + turn_back exclusion findings communicated
to senior for his merge."

git push --force-with-lease origin jingwen-clean

# Switch back to dev branch
git checkout jingwen
```

---

## Quick file-count expectation after cherry-pick

| Bucket | Count (approx) |
|---|---|
| `doc/` (assignment + viz + tasks) | ~80-100 files |
| `source/.../environmental/constants.py` | 1 |
| `source/.../environmental/utils/{navigation.py, scene.py}` | 2 |
| `source/.../environmental/camera_relocalization/*` (minus graph + pr_*.txt + main_branch_update_impact.md) | ~6 |
| `source/.../environmental/novel_path_discovery/*` (minus tracker_*.md + current/discussion/description/feedback/pr_process) | ~6 (`__init__.py, constants.py, demo_utils.py, novel_path_discovery_env.py, novel_path_discovery_env_cfg.py, novel_path_discovery_metrics.py`) |
| `assets/utils/generators/environmental/*` | ~12 (CR + NPD + walkable_grid + shared phase-1) |

---

## Notes / Risks / Open items

- **CR `__init__.py` FD-MC register**: if senior's `origin/main` has the FD-MC `gym.register` block at the same place ours adds it, `Step 4-A Option 1` is clean (`git checkout origin/main -- __init__.py` resolves to senior's version). If different signature, Option 2 manual edit.

- **`environmental/utils/scene.py::load_valid_states`**: only used by our CR FD-MC graph. If we keep after cleanup, it's dead code in the PR (no caller). Either (a) leave it for senior to use, or (b) revert the function. Default = keep (no extra surgery).

- **`fd-camera-relocalization/` viz folder**: contains our GPT-5.4 eval artifacts. Keep as delivery — eval methodology + 3 representative episodes useful even if senior reimplements FD-MC code differently.

- **NPD FD-MC**: not implemented in `jingwen` branch (Q8 deferred per senior's FD/ID feature plan). Nothing to skip here.

- **Phase H (formal G1-G3 random smoke scripts under `tests_jingwen/novel_path_discovery/run_smoke.sh`)**: not delivered. Implicit smoke evidence (GPT eval logs in `logs/SpatialGym-NovelPathDiscovery-v0/`) covers behavior end-to-end but doesn't satisfy tracker §G1-G3 formal-script standard. Consider for a follow-up PR if rigor needed.

- **`doc/tasks/camera-relocalization.md` 2 unticked items** (L16 `Max step truncation + fov_iou in episode_info` + L64 `episode_info per_env fov_iou`): pre-existing doc-vs-code drift (fov_iou is in `_step_info["extras"]` not `episode_info["per_env"]`); not introduced by jingwen. Leave unticked.

- **CR env.py merge conflict potential**: if senior's `origin/main` has Phase A refactor too (different import paths after his sync), `git checkout jingwen -- camera_relocalization_env.py` may overwrite senior's intent. Diff before committing.

---

## Reference

- Memory: [`spatialgym_pr_workflow`](../../../../../../../../.claude/projects/-home-user/memory/spatialgym_pr_workflow.md)
- Tracker (current state): [`tracker_implementation_notes.md`](tracker_implementation_notes.md) §10.1 Phase order block
- Audit log: [`tracker_implementation_notes.md`](tracker_implementation_notes.md) 2026-05-17 / 2026-05-18 entries
