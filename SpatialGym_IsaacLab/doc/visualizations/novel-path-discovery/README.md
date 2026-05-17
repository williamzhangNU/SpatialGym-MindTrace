# Novel Path Discovery — Task validation

> Pending task per [`pending-tasks.md §2`](../../pending-tasks.md#2-novelpathdiscovery--实现-jingwen).
> Env + preprocess + smoke all green; FD-MC integration still pending.

Example pair from `scenesmith/house/scene_099`, d=1:
`init=(10, 10, yaw=1 / N)` → `waypoint=(16, 12, yaw=3 / S)` → `goal=(20, 10, yaw=1 / N)`, `L_opt=7`, `L_demo=11`.

## Demo — what the env shows the agent at turn 0

Demo path overlaid on the scene's walkable bitmap (green = init, pink = waypoint, red = goal, blue = demo polyline):

![scene_overview](scene_overview.png)

| Init view (start of the demo) | Goal view (last frame of the demo) |
|---|---|
| ![init_view](demo_kf_01.png) | ![goal_view](demo_kf_09.png) |

The env injects all 9 demo keyframes captioned with the action that produced each one. The agent receives them in a single user message and then decides what to do.

| 1: Start | 2: `move_forward 1` | 3: `turn_right` | 4: `move_forward 3` | 5: `turn_right` | 6: `move_forward 1` | 7: `turn_left` | 8: `move_forward 2` | 9: `turn_left` (Goal) |
|---|---|---|---|---|---|---|---|---|
| ![](demo_kf_01.png) | ![](demo_kf_02.png) | ![](demo_kf_03.png) | ![](demo_kf_04.png) | ![](demo_kf_05.png) | ![](demo_kf_06.png) | ![](demo_kf_07.png) | ![](demo_kf_08.png) | ![](demo_kf_09.png) |

Pose at each keyframe end: `(10,10,1) → (10,12,1) → (10,12,0) → (16,12,0) → (16,12,3) → (16,10,3) → (16,10,0) → (20,10,0) → (20,10,1)`.

## GPT-5.4 example episode — what the agent did

Single-turn response:

```
<answer>turn_right, move_forward 5, turn_left</answer>
```

Each `move_forward` walks 2 grid cells (`move_step = 0.5 m` / `grid_step = 0.25 m`, so `FORWARD_STEP_CELLS = 2`). 6 atomic actions execute before the per-sub-step goal check fires; the trailing `turn_left` is dropped because the goal was already entered (NPD's partial-walk semantics — `apply_forward_tensor(check_goal=True)`).

| Field | Value |
|---|---|
| `walked_cells` (atomic actions executed) | 6 |
| `step_count` / `max_step` | 6 / 10 |
| `terminated` / `success` | True / True |
| `score = success × min(L_opt/used, 1.0) × 1/(1+α·(turns−1))` | 1 × min(7/6, 1.0) × 1.0 = **1.000** |

The agent beat both the demo (6 atomic steps vs. 11) **and** the BFS optimum (6 vs. `L_opt=7`) by partial-walking into the goal cell mid-`move_forward 5`.

See [`gpt_eval_summary.md`](gpt_eval_summary.md) for per-dataset metrics across the three dataset types.

## Files

| File | Content |
|---|---|
| `scene_overview.png` | Walkable + init / waypoint / goal markers + demo polyline. |
| `demo_kf_{01..09}.png` | The 9 demo keyframes shown to the agent at turn 0. |
| `gpt_eval_summary.md` | GPT-5.4 per-dataset metrics. |
