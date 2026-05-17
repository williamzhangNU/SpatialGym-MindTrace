# Camera Relocalization — GPT-5.4 evaluation summary

K = 2 (variations) × B = 1 (repeats) per dataset on `test_subset` at d=1.

| Dataset | success_rate | done_rate | avg_fov_iou | avg_num_actions | avg_cost | avg_efficiency |
|---|---|---|---|---|---|---|
| interioragent     | **1.00** | 1.00 | 1.000 | 3.5  | 3.5  | 0.750 |
| internscenes-gen  | 0.00     | 0.50 | 0.198 | 8.5  | 8.5  | 0.000 |
| scenesmith        | 0.00     | 0.00 | 0.217 | 15.0 | 15.0 | 0.000 |

`avg_efficiency` is `bfs_distance / actual_cost` averaged over **successful** envs only; the interioragent number (0.75) means the agent used ~1.33× the optimal path on average. The `scenesmith` row maxes out at `avg_num_actions = 15` because the model never emitted `done` and got truncated at `DIFFICULTY_MAX_STEPS[d=1] = 15`.

The successful episode shown in [trajectory_series.png](trajectory_series.png) (`run_20260515_054045 / env0`) is `interioragent` d=1, 5×`move_forward` + 1×`done`, ending at `fov_iou = 1.0` (perfect alignment).
