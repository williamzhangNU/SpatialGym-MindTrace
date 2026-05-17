# Run Report: SpatialGym-CameraRelocalization-v0

| Field | Value |
|---|---|
| Agent | RandomProxyAgent (`random`) |
| Mode | unknown |
| Envs | 4 |
| Max turns | 10 |
| Wall time | 2.6s |
| Started | 2026-05-17T18:15:40.211932 |
| Agent seed | 42 |

## Task Settings

| Setting | Value |
|---|---|
| move_step | 0.5 |
| nav_height | 1.6 |
| difficulty | 1 |
| max_episode_steps | 15 |

## Metrics

| Metric | Value |
|---|---|
| avg_reward | 0.0000 |
| success_rate | 0.0000 |
| avg_num_actions | 10.0000 |
| avg_cost | 12.0000 |
| done_rate | 0.0000 |
| avg_fov_iou | 0.0000 |
| avg_efficiency | 0.0000 |

## Per-Env Results

| env_id | num_actions | total_cost | submitted_done | success | bfs_distance | fov_iou |
|---|---|---|---|---|---|---|
| 0 | 10 | 11 | No | No | 5 | 0.0000 |
| 1 | 10 | 13 | No | No | 5 | 0.0000 |
| 2 | 10 | 13 | No | No | 3 | 0.0000 |
| 3 | 10 | 11 | No | No | 3 | 0.0000 |

## Conversations

### Env 0 — Failed

`actions: 10 | cost: 11 | optimal: 5 | fov_iou: 0.00`

**system:**

You are a camera agent navigating an indoor scene to match a target viewpoint.

Objective: Move to the exact position and facing direction shown in the GOAL image.

Image input:
  Turn 1 — two images: GOAL (the target view) then CURRENT (your view now).
  Turn 2+ — one image: CURRENT (your view now).

Actions (discrete grid, 0.5m steps, 90° rotations; append N to move N steps):
  move_forward [N] — move N×0.5m forward (default 1). Blocked by walls / furniture (no-op).
  turn_left        — rotate 90° counterclockwise.
  turn_right       — rotate 90° clockwise.
  turn_back        — rotate 180°.
  done             — declare your current view matches the goal.

Strategy:
  1. Study the GOAL image — identify furniture, walls, windows, and room layout.
  2. Compare GOAL to CURRENT — determine your approximate location and facing.
  3. Navigate step by step toward the goal viewpoint.
  4. Use done only when both position and facing direction match the GOAL.

Examples: move_forward, move_forward 3, turn_left, turn_back, done
Reply with exactly one action.

Output format: wrap your final answer in answer tags, e.g. <answer>...</answer>. The content inside must be exactly one valid action / choice.

**user:**

GOAL (target to match):
![env0](images/env0_t0_1.png)
CURRENT (your view):
![env0](images/env0_t0_3.png)
What is your first action?

**assistant:**

turn_back

**user:**

Step 1 — CURRENT view:
![env0](images/env0_t1_1.png)
What is your next action?

**assistant:**

turn_back

**user:**

Step 2 — CURRENT view:
![env0](images/env0_t2_1.png)
What is your next action?

**assistant:**

move_forward

**user:**

Step 3 — CURRENT view:
![env0](images/env0_t3_1.png)
What is your next action?

**assistant:**

turn_left

**user:**

Step 4 — CURRENT view:
![env0](images/env0_t4_1.png)
What is your next action?

**assistant:**

turn_right

**user:**

Step 5 — CURRENT view:
![env0](images/env0_t5_1.png)
What is your next action?

**assistant:**

turn_back

**user:**

Step 6 — CURRENT view:
![env0](images/env0_t6_1.png)
What is your next action?

**assistant:**

turn_right

**user:**

Step 7 — CURRENT view:
![env0](images/env0_t7_1.png)
What is your next action?

**assistant:**

move_forward 2

**user:**

Your last move was blocked. Step 8 — CURRENT view:
![env0](images/env0_t8_1.png)
What is your next action?

**assistant:**

turn_right

**user:**

Step 9 — CURRENT view:
![env0](images/env0_t9_1.png)
What is your next action?

**assistant:**

turn_left

**user:**

Step 10 — CURRENT view:
![env0](images/env0_t10_1.png)
What is your next action?

---

### Env 1 — Failed

`actions: 10 | cost: 13 | optimal: 5 | fov_iou: 0.00`

**system:**

You are a camera agent navigating an indoor scene to match a target viewpoint.

Objective: Move to the exact position and facing direction shown in the GOAL image.

Image input:
  Turn 1 — two images: GOAL (the target view) then CURRENT (your view now).
  Turn 2+ — one image: CURRENT (your view now).

Actions (discrete grid, 0.5m steps, 90° rotations; append N to move N steps):
  move_forward [N] — move N×0.5m forward (default 1). Blocked by walls / furniture (no-op).
  turn_left        — rotate 90° counterclockwise.
  turn_right       — rotate 90° clockwise.
  turn_back        — rotate 180°.
  done             — declare your current view matches the goal.

Strategy:
  1. Study the GOAL image — identify furniture, walls, windows, and room layout.
  2. Compare GOAL to CURRENT — determine your approximate location and facing.
  3. Navigate step by step toward the goal viewpoint.
  4. Use done only when both position and facing direction match the GOAL.

Examples: move_forward, move_forward 3, turn_left, turn_back, done
Reply with exactly one action.

Output format: wrap your final answer in answer tags, e.g. <answer>...</answer>. The content inside must be exactly one valid action / choice.

**user:**

GOAL (target to match):
![env1](images/env1_t0_1.png)
CURRENT (your view):
![env1](images/env1_t0_3.png)
What is your first action?

**assistant:**

turn_back

**user:**

Step 1 — CURRENT view:
![env1](images/env1_t1_1.png)
What is your next action?

**assistant:**

turn_back

**user:**

Step 2 — CURRENT view:
![env1](images/env1_t2_1.png)
What is your next action?

**assistant:**

move_forward 2

**user:**

Step 3 — CURRENT view:
![env1](images/env1_t3_1.png)
What is your next action?

**assistant:**

turn_back

**user:**

Step 4 — CURRENT view:
![env1](images/env1_t4_1.png)
What is your next action?

**assistant:**

turn_back

**user:**

Step 5 — CURRENT view:
![env1](images/env1_t5_1.png)
What is your next action?

**assistant:**

move_forward 3

**user:**

Step 6 — CURRENT view:
![env1](images/env1_t6_1.png)
What is your next action?

**assistant:**

turn_right

**user:**

Step 7 — CURRENT view:
![env1](images/env1_t7_1.png)
What is your next action?

**assistant:**

turn_back

**user:**

Step 8 — CURRENT view:
![env1](images/env1_t8_1.png)
What is your next action?

**assistant:**

turn_right

**user:**

Step 9 — CURRENT view:
![env1](images/env1_t9_1.png)
What is your next action?

**assistant:**

turn_back

**user:**

Step 10 — CURRENT view:
![env1](images/env1_t10_1.png)
What is your next action?

---

### Env 2 — Failed

`actions: 10 | cost: 13 | optimal: 3 | fov_iou: 0.00`

**system:**

You are a camera agent navigating an indoor scene to match a target viewpoint.

Objective: Move to the exact position and facing direction shown in the GOAL image.

Image input:
  Turn 1 — two images: GOAL (the target view) then CURRENT (your view now).
  Turn 2+ — one image: CURRENT (your view now).

Actions (discrete grid, 0.5m steps, 90° rotations; append N to move N steps):
  move_forward [N] — move N×0.5m forward (default 1). Blocked by walls / furniture (no-op).
  turn_left        — rotate 90° counterclockwise.
  turn_right       — rotate 90° clockwise.
  turn_back        — rotate 180°.
  done             — declare your current view matches the goal.

Strategy:
  1. Study the GOAL image — identify furniture, walls, windows, and room layout.
  2. Compare GOAL to CURRENT — determine your approximate location and facing.
  3. Navigate step by step toward the goal viewpoint.
  4. Use done only when both position and facing direction match the GOAL.

Examples: move_forward, move_forward 3, turn_left, turn_back, done
Reply with exactly one action.

Output format: wrap your final answer in answer tags, e.g. <answer>...</answer>. The content inside must be exactly one valid action / choice.

**user:**

GOAL (target to match):
*(image omitted)*
CURRENT (your view):
*(image omitted)*
What is your first action?

**assistant:**

turn_right

**user:**

Step 1 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_left

**user:**

Step 2 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 3 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 4 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

move_forward 2

**user:**

Step 5 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

move_forward 3

**user:**

Your last move was blocked. Step 6 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 7 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_back

**user:**

Step 8 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 9 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_back

**user:**

Step 10 — CURRENT view:
*(image omitted)*
What is your next action?

---

### Env 3 — Failed

`actions: 10 | cost: 11 | optimal: 3 | fov_iou: 0.00`

**system:**

You are a camera agent navigating an indoor scene to match a target viewpoint.

Objective: Move to the exact position and facing direction shown in the GOAL image.

Image input:
  Turn 1 — two images: GOAL (the target view) then CURRENT (your view now).
  Turn 2+ — one image: CURRENT (your view now).

Actions (discrete grid, 0.5m steps, 90° rotations; append N to move N steps):
  move_forward [N] — move N×0.5m forward (default 1). Blocked by walls / furniture (no-op).
  turn_left        — rotate 90° counterclockwise.
  turn_right       — rotate 90° clockwise.
  turn_back        — rotate 180°.
  done             — declare your current view matches the goal.

Strategy:
  1. Study the GOAL image — identify furniture, walls, windows, and room layout.
  2. Compare GOAL to CURRENT — determine your approximate location and facing.
  3. Navigate step by step toward the goal viewpoint.
  4. Use done only when both position and facing direction match the GOAL.

Examples: move_forward, move_forward 3, turn_left, turn_back, done
Reply with exactly one action.

Output format: wrap your final answer in answer tags, e.g. <answer>...</answer>. The content inside must be exactly one valid action / choice.

**user:**

GOAL (target to match):
*(image omitted)*
CURRENT (your view):
*(image omitted)*
What is your first action?

**assistant:**

turn_left

**user:**

Step 1 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 2 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 3 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_left

**user:**

Step 4 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 5 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_back

**user:**

Step 6 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_back

**user:**

Step 7 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_right

**user:**

Step 8 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

move_forward 2

**user:**

Step 9 — CURRENT view:
*(image omitted)*
What is your next action?

**assistant:**

turn_back

**user:**

Step 10 — CURRENT view:
*(image omitted)*
What is your next action?

---
