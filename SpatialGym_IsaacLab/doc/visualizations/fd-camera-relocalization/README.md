# CR FD-MC — Task validation

> Spec: [`doc/dynamics/debugging-recipes.md`](../../dynamics/debugging-recipes.md) recipes #1/#3/#10/#11 + the three-artifact convention in [`doc/visualizations.md`](../../visualizations.md).
> Task ID `SpatialGym-CameraRelocalization-FD-MC-v0` ([reg](../../../source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/__init__.py)).
> Artifacts below are taken from the GPT-5.4 evaluation run.

FD-MC = single-turn 4-choice MCQ: given `INITIAL` view + `ACTION` (single nav action or `→`-chained sequence when `path_length > 1`), pick the candidate image showing the post-action scene. CR-specific: init poses come from phase-1's `valid_state_indices` (omni-filtered + best-yaw); `turn_back` is excluded from FD-MC's sampler + prompt vocab (180° flip has zero visual overlap with INITIAL → degenerate MC question). The plain CR task is unaffected.

## GPT-5.4 example episodes

Aggregate metrics: [`gpt_eval_summary.md`](gpt_eval_summary.md).

### Ep 1 — single-step, interioragent, ✅

Action `turn_left` (path_length=1). GT = A, GPT-5.4 picked **A**.

| INITIAL | A (GT ✅) | B | C | D |
|---|---|---|---|---|
| ![episode 1 initial view](ep1_initial.png) | ![episode 1 option A](ep1_A.png) | ![episode 1 option B](ep1_B.png) | ![episode 1 option C](ep1_C.png) | ![episode 1 option D](ep1_D.png) |

### Ep 2 — multi-step with `move_forward`, internscenes-gen, ✅

Action `turn_left → move_forward → move_forward 2` (rotate 90° CCW, then walk 6 grid cells = 1.5 m forward). GT = D, GPT-5.4 picked **D**. Demonstrates compositional reasoning over rotation + translation.

| INITIAL | A | B | C | D (GT ✅) |
|---|---|---|---|---|
| ![episode 2 initial view](ep2_initial.png) | ![episode 2 option A](ep2_A.png) | ![episode 2 option B](ep2_B.png) | ![episode 2 option C](ep2_C.png) | ![episode 2 option D](ep2_D.png) |

### Ep 3 — single-step, scenesmith, ✗

Action `turn_left`. GT = C, GPT-5.4 picked **A**. Residual hard case after removing `turn_back`: `scene_099`'s tight layout means even 90° rotation crosses between visually-disjoint room areas; distractor A happens to look like a natural continuation of INITIAL, so the model picks visual-continuity over correct camera math. Drives scenesmith path=1 down to 25%.

| INITIAL | A (picked ✗) | B | C (GT) | D |
|---|---|---|---|---|
| ![episode 3 initial view](ep3_initial.png) | ![episode 3 option A](ep3_A.png) | ![episode 3 option B](ep3_B.png) | ![episode 3 option C](ep3_C.png) | ![episode 3 option D](ep3_D.png) |

## Recipe-spec artifacts

| Recipe | Artifact | Expectation | Pulled from |
|---|---|---|---|
| #1 smoke | [`recipe1_summary.json`](recipe1_summary.json) | `success_rate` legal float, `n_invalid_envs == 0`, ≥1 `acc_<action>` | path=1 interioragent |
| #3 multi-step | [`recipe3_multistep_action.txt`](recipe3_multistep_action.txt) — `turn_left → turn_right → turn_left` | exactly 2 `→`, no leading/trailing | path=3 interioragent |
| #10 prompt | [`recipe10_prompt_grep.txt`](recipe10_prompt_grep.txt) — `Action vocabulary: 8`, `Pick exactly one: 8`, `<answer>: 8` | all 3 tags ≥ 1 | path=1 interioragent conversations.jsonl |
| #11 action_failed | (no separate file) — scenesmith path=3 hit `n_invalid_envs=4` from blocked `move_forward`, see [`gpt_eval_summary.md`](gpt_eval_summary.md) | `n_invalid_envs > 0`, `success_rate` legal 0-1 | path=3 scenesmith |

## Implementation reference

| Component | File |
|---|---|
| Gym registration (FD-MC entry-point triplet) | [`camera_relocalization/__init__.py:18-29`](../../../source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/__init__.py#L18-L29) |
| TaskGraph (`sample_state` from valid_states, `sample_action` filters `turn_back`, `action_help` without `turn_back`) | [`camera_relocalization_graph.py`](../../../source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/camera_relocalization_graph.py) |
| Hard-negative sampler (`CameraRelocalizationNeighborDistractorSampler`, FOV-IoU `(0.3, 0.8)`, opt-in, not exposed via CLI) | same file |
| Phase-1 valid-state filter (omni + best-yaw) — applied during preprocess, exposed via `pair_candidates.json::valid_state_indices` | [`precompute_state_graph.py`](../../../assets/utils/generators/environmental/precompute_state_graph.py) |
| Generic FD-MC machinery (random path sampler, distractor render, MC prompt builder) | [`forward_mc/`](../../../source/spatial_gym_core/spatial_gym/core/dynamics/forward_mc) |
