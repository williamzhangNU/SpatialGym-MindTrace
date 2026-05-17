# Novel Path Discovery — Task validation

> Pending task per [`pending-tasks.md §2`](../../pending-tasks.md#2-novelpathdiscovery--实现-jingwen).
> Env + preprocess + smoke all green; FD-MC integration still pending.

## Random-agent run

`scripts/analyze.py report` on a K=2 × B=2, d=2, interioragent random smoke. Full markdown is checked in as [`report.md`](report.md). Random never reaches the goal — every episode truncates at `max_step = ⌈0.85 · L_demo⌉`.

## GPT-5.4 example episode — `scenesmith/house/scene_099`, d=1

Pair: `init=(10, 10, yaw=1 / N)` → `waypoint=(16, 12, yaw=3 / S)` → `goal=(20, 10, yaw=1 / N)`, `L_opt=7`, `L_demo=11`.

Scene overview (init = green, waypoint = pink, goal = red, blue = demo path agent will see):

![scene_overview](scene_overview.png)

### Turn 0 — demo keyframes shown to the agent

The env injects `K` keyframes captioned with the demo action that produced each one (per [`tracker_interaction.md` §4c](../../../source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/tracker_interaction.md)). The agent sees these 9 frames in a single user message before deciding what to do.

| Frame | Demo action label | Pose at frame end | Image |
|---|---|---|---|
| 1 | (Start state)               | (10, 10, 1) | ![](demo_kf_01.png) |
| 2 | after `move_forward 1`      | (10, 12, 1) | ![](demo_kf_02.png) |
| 3 | after `turn_right`          | (10, 12, 0) | ![](demo_kf_03.png) |
| 4 | after `move_forward 3`      | (16, 12, 0) | ![](demo_kf_04.png) |
| 5 | after `turn_right`          | (16, 12, 3) | ![](demo_kf_05.png) |
| 6 | after `move_forward 1`      | (16, 10, 3) | ![](demo_kf_06.png) |
| 7 | after `turn_left`           | (16, 10, 0) | ![](demo_kf_07.png) |
| 8 | after `move_forward 2`      | (20, 10, 0) | ![](demo_kf_08.png) |
| 9 | after `turn_left` (Goal state) | (20, 10, 1) | ![](demo_kf_09.png) |

### Turn 0 — agent's response

```
<answer>turn_right, move_forward 5, turn_left</answer>
```

The whole chain runs in a single turn. `step_states` walks 6 atomic steps before the env's per-sub-step goal check fires; the trailing `turn_left` is dropped because the goal was already entered (NPD's partial-walk semantics — see `apply_forward_tensor(check_goal=True)`).

| Field | Value |
|---|---|
| `walked_cells` | 6 |
| `step_count` (vs. `max_step` 10) | 6 / 10 |
| `terminated` | True |
| `success` | True |
| `score = success × (L_opt/used) × 1/(1+α·(turns−1))` | 1.000 × (7/6, capped to 1.0) × 1.0 = **1.000** |

The agent beat the demo (used 6 atomic steps vs. demo's 11) **and** the optimal path (6 vs. `L_opt=7`) thanks to the partial-walk into the goal cell.

See [`gpt_eval_summary.md`](gpt_eval_summary.md) for per-dataset metrics across the three dataset types.

## Files

| File | Content |
|---|---|
| `report.md` | `scripts/analyze.py report` markdown for the random smoke. |
| `images/` | Per-turn render PNGs referenced by `report.md`. |
| `scene_overview.png` | Walkable + init / waypoint / goal markers + demo polyline. |
| `demo_kf_{01..09}.png` | The 9 demo keyframes shown to the agent at turn 0. |
| `gpt_eval_summary.md` | GPT-5.4 per-dataset metrics. |
