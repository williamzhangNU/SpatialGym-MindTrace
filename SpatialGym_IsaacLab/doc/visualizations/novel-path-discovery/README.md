# Novel Path Discovery — Task validation

> Pending task per [`pending-tasks.md §2`](../../pending-tasks.md#2-novelpathdiscovery--实现-jingwen).
> Env + preprocess + smoke all green; FD-MC integration still pending Phase G.

## Scene + init / goal overview (kujiale_0035, d=1)

The agent sees `K` demo keyframes at turn 0 (a **suboptimal** Start → Waypoint → Goal tour, here `L_demo = 9` vs. `L_opt = 6`) and must reach the goal cell along a shorter path.

`init = (-14, 10, yaw_idx=1 / North)` → `waypoint = (-12, 10, yaw_idx=3 / South)` → `goal = (-18, 8, yaw_idx=0 / East)`.
Purple polyline is the demo path the agent is shown; the agent's actual run can deviate.

![scene_overview](scene_overview.png)

## Random-agent run

`scripts/analyze.py report` on a K=2 × B=2, d=2, interioragent random smoke. Full markdown is checked in as [`report.md`](report.md). Random never reaches the goal — every episode truncates at `max_step = ⌈0.85 · L_demo⌉`.

## GPT-5.4 episode (success vs. failure)

A successful episode from `run_20260516_225839 / env1` (`scenesmith`, d=1):
single-turn reply `turn_right, move_forward 5, turn_left` — 6 atomic steps vs. demo length 11, `score = 1.000`.

### Demo keyframes shown at turn 0

![trajectory_series](trajectory_series.png)

Left-to-right: the 9 demo keyframes the agent saw before issuing its action chain. NPD doesn't render a separate "after-action" image — once the chain runs and the agent enters the goal cell, the episode auto-terminates within that same turn.

### Final view vs. failure

| ✅ success goal-view (GPT-5.4) | ❌ truncated final (random) |
|---|---|
| ![success](success_final.png) | ![failure](failure_final.png) |

The success image is the goal keyframe from the GPT episode (last demo frame in the series above — agent reached this cell). The failure image is the random agent's final view at truncation.

See [`gpt_eval_summary.md`](gpt_eval_summary.md) for per-dataset GPT-5.4 numbers across all three dataset types.

## Files

| File | Content |
|---|---|
| `report.md` | `scripts/analyze.py report` markdown for the random smoke. |
| `scene_overview.png` | Walkable bitmap with init / waypoint / goal markers + demo polyline. |
| `success_final.png` | Goal-cell view from `run_20260516_225839 / env1` (GPT-5.4 success). |
| `failure_final.png` | Final-turn view of the random truncated episode. |
| `trajectory_series.png` | 9-frame demo-keyframe montage shown at turn 0 of the GPT-5.4 episode. |
| `gpt_eval_summary.md` | GPT-5.4 per-dataset metrics (success / score / path_eff / turn_eff). |
