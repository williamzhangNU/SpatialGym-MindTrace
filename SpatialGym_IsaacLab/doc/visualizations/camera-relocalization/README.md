# Camera Relocalization — Task validation

> Spec: `doc/tasks/camera-relocalization.md` (K=2×B=2 random + multi-difficulty + blocked + `done` checks).
> Random-agent report below is the spec-required artifact; the GPT-5.4 example illustrates one end-to-end episode and its action-to-image alignment.

## Random-agent run

`scripts/analyze.py report` on a K=2 × B=2, d=1, interioragent smoke (`logs/cr-d1/...`).
Full markdown is checked in as [`report.md`](report.md); random never reaches the goal, so every episode truncates at `DIFFICULTY_MAX_STEPS[d=1] = 15` steps.

## GPT-5.4 example episode — `kujiale_0003`, d=1

Goal pose `(ix=-23, iy=2, yaw_idx=0 / East)`, `bfs_distance = 3`. The agent submitted `done` at turn 6 with `fov_iou = 0.42` (partial alignment — pos was off by a few cells).

`pose_overlay.png` (sample d=1 pair on the scene's walkable bitmap; the runtime random sampler picks one of 12 matching pairs):

![pose_overlay](pose_overlay.png)

| Goal view (shown to agent at turn 0) | Init view (agent at start) |
|---|---|
| ![goal_view](goal_view.png) | ![init_view](init_view.png) |

### Action ↔ resulting view

| Turn | Action emitted | View after action |
|---|---|---|
| 0 | `move_forward`  | ![](turn_1_after.png) |
| 1 | `turn_back`     | ![](turn_2_after.png) |
| 2 | `turn_back`     | ![](turn_3_after.png) |
| 3 | `turn_back`     | ![](turn_4_after.png) |
| 4 | `move_forward`  | ![](turn_5_after.png) |
| 5 | `turn_back`     | ![](turn_6_after.png) |
| 6 | `done`          | (episode terminates) |

The agent did submit `done` (the spec-required terminate path) — `terminated = True`, `success = False` because pose didn't match the goal exactly. This is a clean illustration of the full env lifecycle: per-turn render → agent action → env step → next render → final `done` → termination + success check.

See [`gpt_eval_summary.md`](gpt_eval_summary.md) for per-dataset GPT-5.4 numbers across `interioragent` / `internscenes-gen` / `scenesmith` from an earlier batch.

## Files

| File | Content |
|---|---|
| `report.md` | `scripts/analyze.py report` markdown for the random K=2×B=2 d=1 run. |
| `images/` | Per-turn render PNGs referenced by `report.md`. |
| `pose_overlay.png` | Sample d=1 pair on `kujiale_0003` walkable bitmap (legend at top). |
| `goal_view.png` | First-person render at goal pose (agent sees this at turn 0). |
| `init_view.png` | First-person render at agent's start pose. |
| `turn_{1..6}_after.png` | Views after each action emitted by the GPT-5.4 example episode. |
| `gpt_eval_summary.md` | GPT-5.4 per-dataset metrics. |
