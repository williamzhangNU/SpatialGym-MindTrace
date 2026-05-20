# Camera Relocalization FD-MC — GPT-5.4 evaluation summary

Task: `SpatialGym-CameraRelocalization-FD-MC-v0` · Distractor: `RandomDistractorSampler` (default) · `num_distractors = 3` (4-choice MCQ) · K = 2 × B = 4 = 8 envs per (dataset, path_length) · 2 path_lengths × 3 datasets = 6 runs · 2026-05-18.

Setup notes:
- **`sample_state` uses phase-1 valid states**: init poses come from `pair_candidates.json::valid_state_indices` (omni-filtered + best-yaw) instead of raw walkable × random yaw, avoiding dead-corner / wall-facing inits.
- **`turn_back` excluded from FD-MC**: 180° flip has zero visual overlap with `INITIAL`, so the MC question would collapse to pose matching against random distractors with no spatial anchor. `CameraRelocalizationGraph.sample_action` + `action_help` are filtered on the FD-MC path; the plain CR task is unaffected.

Random baseline (D=3 distractors): `1 / (D+1) = 25%`.

| Path length | interioragent | internscenes-gen | scenesmith |
|---|---|---|---|
| **1** (single-step) | 87.5% | 75.0% | 25.0% |
| **3** (3-action chain joined by `→`) | 50.0% | **100.0%** | 25.0% (4 invalid envs from blocked `move_forward`) |

Average **60.4%** across 44 valid envs (out of 48). ~2.4× random baseline.

Observations:
- `interioragent` and `internscenes-gen` solidly above baseline. The model can reason about rotation + forward chains when the scene visuals stay coherent across yaw changes.
- `scenesmith` sits at 25% — the hardest dataset. Tight rooms mean even 90° rotation can cross between visually disjoint areas, and the small valid-state pool lets distractors incidentally look "more INITIAL-like" than the true GT (visual-continuity heuristic beats correct camera math).
- `scenesmith` path=3 hit 4 `action_failed` envs (blocked `move_forward`), which FD's metric correctly drops from the denominator (recipe #11 expectation).

