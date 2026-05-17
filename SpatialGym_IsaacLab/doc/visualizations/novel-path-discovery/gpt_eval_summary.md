# Novel Path Discovery — GPT-5.4 evaluation summary

K = 2 (variations) × B = 1 (repeats) per dataset on `test_subset` at d=1.
Run timestamp: 2026-05-16 (post K_MAX = 25 + `<answer>` template fix).

Score formula: `score = success × min(L_opt / used_steps, 1.0) × 1 / (1 + 0.05 · (turns − 1))`.

| Dataset | success_rate | avg_score | avg_path_eff | avg_turn_eff | avg_turns |
|---|---|---|---|---|---|
| interioragent     | **1.00** | 0.750 | 0.750 | 1.000 | 1.0 |
| internscenes-gen  | 0.50     | 0.500 | 0.500 | 0.917 | 3.0 |
| scenesmith        | **1.00** | 0.850 | 0.850 | 1.000 | 1.0 |

Two of the three datasets saw 100% success; in both cases the agent chained the entire path into a single turn (`avg_turns = 1`), which is what NPD's score function rewards (`turn_eff = 1.0`).

The score-1.000 episode in this batch was `run_20260516_225839 / env1` (`scenesmith`):
single-turn reply `turn_right, move_forward 5, turn_left` — 6 atomic steps executed vs. demo length 11, `L_opt = 7`, `score = 1.000`. This episode is the one walked through step-by-step in the parent [`README.md`](README.md).
