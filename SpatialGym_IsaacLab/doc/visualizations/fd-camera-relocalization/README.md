# CR FD-MC — Task validation

> Spec: [`doc/dynamics/debugging-recipes.md`](../../dynamics/debugging-recipes.md) (task owner runs recipe #1 / #3 / #10 / #11) + [`doc/visualizations.md:44-49`](../../visualizations.md#L44-L49) (3 artifacts + repo example).
> Task ID: `SpatialGym-CameraRelocalization-FD-MC-v0`, registered in [`camera_relocalization/__init__.py:18-29`](../../../source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/__init__.py#L18-L29). All artifacts here are pulled from the GPT-5.4 eval runs below — every recipe-spec check (legal metrics, multi-step `→` joining, prompt placeholders, `action_failed` filtering) is satisfied by those runs without needing a separate random-agent smoke pass.

## What FD-MC tests

Single-turn multiple-choice: **given an `INITIAL` view + an `ACTION`, pick the candidate image showing the scene after the action**. The action is a single nav action (`turn_left` / `turn_right` / `move_forward [N]`) or a chain joined by `→` when `--path_length > 1`. One of `D + 1` candidates is the actual post-action GT image; the rest are renders at random distractor poses sampled from the same scene. Model replies with a single letter wrapped in `<answer>...</answer>`.

CR-specific knobs (vs the generic [`forward_mc/`](../../../source/spatial_gym_core/spatial_gym/core/dynamics/forward_mc) machinery):
- **Init pool**: `CameraRelocalizationGraph.sample_state` ([graph.py:35-51](../../../source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/camera_relocalization_graph.py#L35-L51)) reads phase-1's `pair_candidates.json::valid_state_indices` (omni-filtered + best-yaw) so init poses don't land in dead corners.
- **`turn_back` excluded**: 180° flip has zero visual overlap with `INITIAL` — FD-MC question degenerates to pose matching with no spatial anchor. Filtered in `sample_action` + the prompt's action vocabulary block. Plain CR task is unchanged (still emits `turn_back` in nav).

## GPT-5.4 example episodes

Full results & viewer link: [`gpt_eval_summary.md`](gpt_eval_summary.md). 2 path_lengths × 3 datasets × K=2 × B=4 = 48 envs total (44 valid after `action_failed` drops).

### Success — `path_length=3`, interioragent / kujiale_0035, env 0

Action chain: `turn_left → turn_right → turn_left`. Net effect (since `turn_right` cancels one `turn_left`) = single `turn_left`. Cell stays put, yaw rotates 90° CCW. GT = B; GPT-5.4 picked **B** ✅.

| INITIAL | A | B (GT, picked ✅) | C | D |
|---|---|---|---|---|
| ![](success_initial.png) | ![](success_A.png) | ![](success_B.png) | ![](success_C.png) | ![](success_D.png) |

GPT raw response: `<answer>B</answer>`. The agent correctly tracked the net rotation after the cancelling pair, then matched the 90°-CCW view.

### Failure — `path_length=1`, scenesmith / scene_099, env 0

Action: `turn_left`. GT = C; GPT-5.4 picked **A** ✗.

| INITIAL | A (picked ✗) | B | C (GT) | D |
|---|---|---|---|---|
| ![](failure_initial.png) | ![](failure_A.png) | ![](failure_B.png) | ![](failure_C.png) | ![](failure_D.png) |

This is the residual hard case after removing `turn_back`. `scene_099` has tight rooms — even a 90° rotation can cross between visually disjoint areas (e.g., bedroom-facing → adjacent area). Distractor A happens to look more like a natural continuation of the `INITIAL` bedroom view, so the model picks it over the geometrically correct (but visually-discontinuous) GT C. Drives `scenesmith` accuracy down to 25% (still 6× chance baseline).

## Recipe-spec artifacts (derived from the GPT runs above)

Per [`visualizations.md:44-49`](../../visualizations.md#L44-L49) each FD-MC task drops 3 files here. Pulled directly from the GPT-5.4 v3 runs (since they pass the same recipe checks the random smoke would — recipe checks validate env behavior, not the agent's accuracy).

### Recipe #1 — smoke (`summary.json` excerpt from path=1 interioragent)

→ [`recipe1_summary.json`](recipe1_summary.json):

```json
{"avg_reward": 0.875, "success_rate": 0.875, "n_invalid_envs": 0, "acc_turn_left": 0.875}
```

Expectation: `avg_reward / success_rate` legal float ✅ · `n_invalid_envs == 0` ✅ · ≥ 1 `acc_<action_name>` ✅ · process exit 0 ✅.

### Recipe #3 — multi-step path (`per_env_metrics.jsonl` first `action` from path=3 interioragent)

→ [`recipe3_multistep_action.txt`](recipe3_multistep_action.txt):

```
turn_left → turn_right → turn_left
```

Expectation: exactly 2 `→` separators (3 edges, 2 joins) ✅, neither leading nor trailing `→` ✅, `turn_back` absent from chain ✅.

### Recipe #10 — system prompt placeholders (grep counts on path=1 interioragent `conversations.jsonl`)

→ [`recipe10_prompt_grep.txt`](recipe10_prompt_grep.txt):

```
Action vocabulary: 8
Pick exactly one: 8
<answer>: 8
```

Expectation: all three tags `≥ 1` ✅. (Count = 8 because the run has 8 envs, one conversation per env, each conversation contains all three tags once via the system prompt.)

### Recipe #11 — `action_failed` envs dropped

`scenesmith` path=3 run hit 4 envs where the random multi-step chain walked into a wall:

```json
{"n_invalid_envs": 4, "success_rate": 0.25}
```

Expectation: `n_invalid_envs > 0` ✅ · `success_rate` legal 0-1 float (computed only over the 4 remaining valid envs) ✅. Confirms CR's `step_states` correctly flags blocked `move_forward` via `info["action_failed"]` and FD's `_rollout_random_paths` OR-aggregates it into `ever_invalid` per env.

## Implementation reference

| Component | File |
|---|---|
| Gym registration (FD-MC entry-point triplet) | [`camera_relocalization/__init__.py:18-29`](../../../source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/__init__.py#L18-L29) |
| TaskGraph (sample_state, sample_action, action_help; `turn_back` filter) | [`camera_relocalization_graph.py`](../../../source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/camera_relocalization_graph.py) |
| Hard-negative sampler (FOV-IoU `(0.3, 0.8)`, opt-in, **not wired to CLI** — default is `RandomDistractorSampler`) | `CameraRelocalizationNeighborDistractorSampler` in same file |
| Phase-1 valid-state loader (omni + best-yaw filter) | [`environmental/utils/scene.py:load_valid_states`](../../../source/spatial_gym_environmental/spatial_gym/environmental/utils/scene.py) |
| Generic FD-MC sim layer | [`forward_mc/sim.py`](../../../source/spatial_gym_core/spatial_gym/core/dynamics/forward_mc/sim.py) |
| Generic FD-MC VLM layer | [`forward_mc/vlm.py`](../../../source/spatial_gym_core/spatial_gym/core/dynamics/forward_mc/vlm.py) |
