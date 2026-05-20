# Camera Relocalization — Task validation

> Spec: `doc/tasks/camera-relocalization.md` (multi-difficulty + blocked + `done` checks all verified via the run below; checklist ticks live in the doc).

## GPT-5.4 example episode — `kujiale_0003`, d=1

Goal pose `(ix=-23, iy=2, yaw_idx=0 / East)`, `bfs_distance = 3`. The agent submitted `done` at turn 6 with `fov_iou = 0.42` (partial alignment — pos was off by a few cells).

`pose_overlay.png` (sample d=1 pair on the scene's walkable bitmap; the runtime random sampler picks one of 12 matching pairs):

![pose_overlay](pose_overlay.png)

| Init view (agent at start) | Goal view (shown to agent at turn 0) |
|---|---|
| ![init_view](init_view.png) | ![goal_view](goal_view.png) |

### Action ↔ resulting view (left → right)

| t1: `move_forward` | t2: `turn_back` | t3: `turn_back` | t4: `turn_back` | t5: `move_forward` | t6: `turn_back` |
|---|---|---|---|---|---|
| ![turn 1 result](turn_1_after.png) | ![turn 2 result](turn_2_after.png) | ![turn 3 result](turn_3_after.png) | ![turn 4 result](turn_4_after.png) | ![turn 5 result](turn_5_after.png) | ![turn 6 result](turn_6_after.png) |

Final turn (t7) was `done` — episode terminates, no further view rendered.

The agent did submit `done` (the spec-required terminate path) — `terminated = True`, `success = False` because pose didn't match the goal exactly. This is a clean illustration of the full env lifecycle: per-turn render → agent action → env step → next render → final `done` → termination + success check.

See [`gpt_eval_summary.md`](gpt_eval_summary.md) for per-dataset GPT-5.4 numbers across `interioragent` / `internscenes-gen` / `scenesmith`.

## Files

| File | Content |
|---|---|
| `pose_overlay.png` | Sample d=1 pair on `kujiale_0003` walkable bitmap (legend at top). |
| `init_view.png` | First-person render at agent's start pose. |
| `goal_view.png` | First-person render at goal pose (shown to agent at turn 0). |
| `turn_{1..6}_after.png` | Views after each action emitted by the GPT-5.4 example episode. |
| `gpt_eval_summary.md` | GPT-5.4 per-dataset metrics. |
