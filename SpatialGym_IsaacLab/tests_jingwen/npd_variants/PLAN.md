# NPD text-only ablation — plan

> Status: **plan, not implemented**. Experiment lives entirely under
> `tests_jingwen/npd_variants/` — **zero changes to `source/`** so nothing here
> ever reaches a PR.

## 1. Goal & hypothesis

NPD shows the agent a *demo* (a deliberately sub-optimal S→waypoint→G path) and
asks it to reach the Goal in fewer steps than the demo (`max_step = ⌈0.85·L_demo⌉`).

**Concern:** the demo is, in essence, an *action sequence*. A model may be able
to compute the net displacement and a shortcut purely symbolically — without
ever needing the demo keyframe images, and maybe without any vision at all.
Images would only matter for avoiding `unwalkable` cells on the shortcut.

**Test it with an ablation:** strip vision in stages and see if success holds.

## 2. The three variants

| | Turn 0 (demo) | Turn ≥1 (active) | Isolates |
|---|---|---|---|
| **V0** baseline | K keyframe **images** + labels | `executed: … Steps: N/L. CURRENT view: <IMG>` | control |
| **V1** demo-text | demo as **action-sequence text** | **byte-identical to V0** | "are the demo *images* needed?" |
| **V2** pure-text | demo as action-sequence text | V0 line with `CURRENT view: <IMG>` **removed** | "is vision needed at all?" |

Reading: V0→V1 gap = demo images matter; V1→V2 gap = inference vision matters;
**V2 ≈ V0 ⇒ strong evidence NPD is solvable without vision.**

**This is a pure-removal ablation** — V1/V2 give the agent strictly *less*, never
a newly-designed text modality. V2 has no textual scene description: the agent
dead-reckons its position from the `executed:` history and only learns about
walls from the existing `blocked` / `action_failed` feedback.

## 3. Experimental design

- **Datasets (3):** interioragent, internscenes-gen, scenesmith. Single-dataset
  manifest constraint ⇒ one eval run per dataset (cannot mix).
- **Scenes:** 2 per dataset, pinned (see §6e mini-manifests) so the *same* 2
  scenes appear at every difficulty and every variant.
- **Difficulty:** d1, d2, d3 — `env.difficulty` is a per-run scalar, so it is
  looped (one run each), mirroring `doc/tasks/camera-relocalization.md`'s
  `for d in 1 2 3`.
- **Per variant:** 3 datasets × 3 difficulties × (K=2 scenes, B=1) = **18 tasks**.
- **Total:** 3 variants × 18 = **54 episodes**, across **27 eval runs**
  (3 ds × 3 diff × 3 variant), 2 envs each.
- **B = 1.** NPD's `B` repeats deliberately re-sample the *same* pair (variance
  measurement, by design — see task docs); not useful for this ablation, so B=1.

### Paired comparison (the key to power with small N)

V0/V1/V2 **must** evaluate the *identical* pair set. Same manifest + same
`env.seed` + same `num_variations`/`num_repeats`/`difficulty` ⇒ same K×B ⇒ same
`variation_id` → same RNG → same `(init, goal, demo)` per env. Only the VLMEnv
differs. So for every `(dataset, scene, difficulty)` the three variants see the
exact same task, and we measure the *within-task* V0→V1→V2 delta — far stronger
than an unpaired comparison at N=18.

⇒ The driver passes a fixed `env.seed` to all 27 runs.

## 4. Isolation principle

`format_observation` / `_extract_images` live on `NovelPathDiscoveryVLMEnv`. The
variants are **subclasses** that override only those two methods. Per
`CLAUDE.md`, text↔tensor mapping belongs in the VLM-env layer, and the
orchestrator/agent are image-agnostic (they pass whatever conversation the
VLMEnv builds). So the whole experiment is task-layer code with **no `source/`
edits**.

`scripts/evaluate.py` hard-codes `vlm_env = env.unwrapped.create_vlm_env()`
(non-substitutable). ⇒ we ship our own entry script (§6c) that mirrors
`evaluate.py` but swaps the VLMEnv construction by `--variant`.

## 5. Files to create (all under `tests_jingwen/npd_variants/`)

| File | Purpose |
|---|---|
| `PLAN.md` | this file |
| `text_demo_vlmenv.py` | `TextDemoNPDVLMEnv(NovelPathDiscoveryVLMEnv)` — V1/V2 via a `mode` flag; + demo→action-sequence helper |
| `make_ablation_manifests.py` | build pinned 2-scene mini-manifests per dataset |
| `run_npd_variants.py` | entry script — mirrors `evaluate.py`, `--variant v0/v1/v2` |
| `run_npd_variants.sh` | driver — triple loop dataset × difficulty × variant (27 runs) |
| `build_ablation_html.py` | one combined comparison HTML (V0/V1/V2 side-by-side per task) |

## 6. Component specs

### 6a. `text_demo_vlmenv.py` — variant VLMEnv

```python
class TextDemoNPDVLMEnv(NovelPathDiscoveryVLMEnv):
    """V1/V2 ablation env. mode: 'v1' (demo-text) | 'v2' (pure-text)."""
```

- `format_observation(env_idx)`:
  - **turn 0:** build the text demo (no image placeholder):
    ```
    DEMO (suboptimal, length {L_demo} steps):
    {action sequence}
    You are now at the Start state. Find a shorter path to the Goal cell.
    ```
    Wording kept as close to V0's turn-0 text as possible, minus the
    "your current view = Frame 1" clause (no frames).
  - **turn ≥1:** `mode == "v1"` → `return super().format_observation(...)`
    (unchanged). `mode == "v2"` → same as super **but drop the trailing
    `CURRENT view: {IMAGE_PLACEHOLDER}` line** — keep
    `This turn executed: … Steps so far: N / demo length L.`
- `_extract_images(env_idx, ...)`:
  - **turn 0:** return `[]` for both V1 and V2 (no demo images).
  - **turn ≥1:** `v1` → `super()` (current-view image); `v2` → `[]`.

~50–60 lines. No new prompt *content* is invented — V1 reuses V0's active
prompt verbatim; V2 only removes one line.

### 6b. Demo → action-sequence text

Source: the env already stores `_demo_labels[env_idx]` — keyframe labels like
`["Start state", "after move_forward 1", "after turn_left",
"after move_forward 3", "after turn_back (Goal state)"]`.

Keyframe-merge semantics (`demo_utils.extract_keyframes`): a label
`after move_forward N` represents **N** consecutive forward atomic steps
(N ≤ `KEYFRAME_FORWARD_CAP` = 3); `after turn_X` is one turn.

Reconstruction (skip index 0; strip ` (Goal state)` suffix):
- `after move_forward N` → N forward steps
- `after turn_X` → one `turn_X`

Then merge consecutive forwards for a clean rendering, e.g.:
```
turn_back, move_forward 3, turn_left, move_forward 2, turn_right, move_forward 1
```

**No S/G coordinates** are included — V0's image demo shows scenes, not
coordinates; a faithful ablation gives only the action sequence and lets the
model integrate it mentally. (Self-contained from `_demo_labels`; if exactness
is ever in doubt, the fallback is to re-read `demo_path` from the scene's
`pairs.json`.)

### 6c. `run_npd_variants.py` — entry script

Mirror of `scripts/evaluate.py` (~66 lines): same `@hydra_task_config`, same env
build, same `MultiTurnOrchestrator`. **One change** — the VLMEnv line:

```python
if variant == "v0":
    vlm_env = env.unwrapped.create_vlm_env()           # standard NPD VLMEnv
else:
    vlm_env = TextDemoNPDVLMEnv(env.unwrapped, NovelPathDiscoveryVLMEnvCfg(),
                                mode=variant)           # v1 / v2
```

Adds `--variant {v0,v1,v2}`. Everything else (trajectory logging, image logging,
orchestrator) reused unchanged ⇒ output format identical to standard runs ⇒ the
existing HTML tooling can read it.

### 6d. `run_npd_variants.sh` — driver

Modeled on `tests_jingwen/novel_path_discovery/run_phaseE_gpt54_npd.sh`. Triple
loop:

```
for variant in v0 v1 v2:
  for ds in interioragent internscenes-gen scenesmith:
    for d in 1 2 3:
      run_npd_variants.py --task SpatialGym-NovelPathDiscovery-v0 \
        --agent api --variant $variant --headless --max_turns 25 \
        --save_trajectories --log_image_envs 2 --log_dir <root> \
        env.manifest=<ablation manifest for ds> \
        env.num_variations=2 env.num_repeats=1 env.difficulty=$d \
        env.seed=<FIXED> env.camera_width=384 env.camera_height=384 \
        agent.model=gpt-5.4
      # capture the created run_<ts> dir, tag it (variant, ds, d)
```

27 runs, sequential (datasets/sims cannot run in parallel — see runtime tips).
Each run logs progress; the script appends a line to a manifest mapping
`(variant, ds, d) → run dir` for the HTML builder.

### 6e. `make_ablation_manifests.py` — pinned mini-manifests

For each dataset, read `manifest_npd_<ds>.json`, pick the **first 2 entries
whose `difficulty_counts` has d1>0 AND d2>0 AND d3>0**, write
`manifest_npd_<ds>_ablation.json` with exactly those 2. Guarantees the same 2
scenes at every difficulty and every variant (otherwise the d3 run's
difficulty filter could pick different scenes than d1).

### 6f. `build_ablation_html.py` — one combined, tabbed HTML

Self-contained single page (embedded CSS + JS, no server), modeled on the
tabbed eval-viewer pattern: an overall-results panel on top, then tab-switched
per-task case studies.

**Top — overall results:**
- Summary table: success rate (+ avg score) for every
  `variant × dataset × difficulty` cell — the whole 3×3×3 grid at a glance.
- The headline question is V0 vs V1 vs V2, so also a compact per-variant
  roll-up (overall success rate per variant).

**Per-task case studies — three independent tab groups (JS show/hide):**
- **Variant** tabs: `V0` / `V1` / `V2` / `all (stacked)`
- **Dataset** tabs: `interioragent` / `internscenes-gen` / `scenesmith`
- **Difficulty** tabs: `d1` / `d2` / `d3`
- Selecting `(variant, dataset, difficulty)` shows that slice's task cards
  (2 scenes). `all (stacked)` on the variant group renders the V0, V1, V2
  sections one after another for the chosen dataset + difficulty — that is how
  you eyeball the paired V0→V1→V2 difference on the same task.
- No rebuild needed to switch — pure client-side toggle.

**Each task card = full interaction flow:**
- Header: `dataset / scene / difficulty`, `init / goal / L_opt / L_demo / tier`,
  final `success` badge + `score`.
- Body: turn 0 (demo — keyframe images for V0, action-sequence text for V1/V2),
  then every turn's prompt (`executed / steps` + current-view image for V0/V1,
  text-only for V2) and the agent's response. System prompt collapsible.
- Reuse `generate_eval_website.py`'s per-turn text/`<IMAGE>`-placeholder
  interleaving for the rendering.

Consumes the 27 run dirs via the `(variant, ds, d) → run dir` map from §6d.

## 7. Run & tracking

- Run `run_npd_variants.sh` in the background; **track live** — 27 Isaac Sim
  launches, each can silently hang (per runtime tips). Watch the per-run
  progress lines; if a run stalls, stop and inspect.
- Cost: 54 GPT-5.4 multi-turn episodes (≤25 turns each) + 27 sim startups.
- After all runs: `make` the HTML, eyeball V0/V1/V2 per task.

## 8. Workflow (agreed)

1. **(now)** write this plan + self-audit + cross-check vs existing scripts.
2. After sign-off → implement the files; re-check the code is clean and the
   logic is correct.
3. **Smoke** → run V0/V1/V2 with the **random** agent first (cheap, no API) to
   verify the pipeline end-to-end: zero-image V2 turns, demo-text rendering,
   trajectory logging, HTML build. Run enough smoke to be confident; fix
   anything before spending GPT budget.
4. After smoke is clean → GPT-5.4 eval, tracked live.
5. Build the combined HTML; review.

This is an **informal, ablation-like experiment** — keep it lean; don't
over-engineer. Raise any issue in chat as it comes up.

## 9. Open decisions for sign-off

1. **Seed** — rely on the deterministic default (just confirm it is fixed, not
   time-based) so V0/V1/V2 sample identical pairs; or freeze an explicit value.
2. **Confound note (V2):** V2 gives strictly *less* than V0, so "V2 succeeds"
   is a clean "vision not needed" — no confound. (Recorded for interpretation,
   not an action item.)
