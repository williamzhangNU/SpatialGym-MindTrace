# Camera Relocalization — Task validation

> Spec: `doc/tasks/camera-relocalization.md` (K=2×B=2 random + multi-difficulty + blocked + `done` checks).
> Random-agent report below is the spec-required artifact; GPT-5.4 numbers are an additional sanity check.

## Random-agent run

`scripts/analyze.py report` on a K=2 × B=2, d=1, interioragent smoke (`logs/cr-d1/...`).
The full markdown is checked in as [`report.md`](report.md); the agent unsurprisingly
never reaches the goal, so the run truncates at `DIFFICULTY_MAX_STEPS[1] = 15` steps.

## Start / goal pose overlay (kujiale_0035, d=1)

`init = (-16, 8, yaw_idx=1 / North)` → `goal = (-18, 8, yaw_idx=0 / East)`, `bfs_distance = 3`.

![pose_overlay](pose_overlay.png)

## GPT-5.4 episode (success vs. failure)

A successful episode from `run_20260515_054045 / env0` (interioragent, d=1):
5 `move_forward` + 1 `done`, final `fov_iou = 1.0`.

### Trajectory series

![trajectory_series](trajectory_series.png)

Left-to-right: init view at `t=0`, four `move_forward` steps (`t=1..4`), final view at `t=5` just before `done`.

### Final view vs. failure

| ✅ success final (GPT-5.4) | ❌ truncated final (random, d=1) |
|---|---|
| ![success](success_final.png) | ![failure](failure_final.png) |

The failure image is the agent's view at the truncation step of `cr-d1/env0`. Compared with the success final, the random agent ends up facing a corridor wall rather than the goal cell.

See [`gpt_eval_summary.md`](gpt_eval_summary.md) for per-dataset GPT-5.4 numbers across `interioragent` / `internscenes-gen` / `scenesmith`.

## Files

| File | Content |
|---|---|
| `report.md` | `scripts/analyze.py report` markdown for the random K=2×B=2 d=1 run. |
| `pose_overlay.png` | Sample pair (`kujiale_0035` d=1) drawn on the scene's walkable bitmap. |
| `success_final.png` | Final-turn view of `run_20260515_054045 / env0` (GPT-5.4 success). |
| `failure_final.png` | Final-turn view of `cr-d1 / env0` (random truncated). |
| `trajectory_series.png` | 6-frame montage of the GPT-5.4 success episode (init → 4× forward → done). |
| `gpt_eval_summary.md` | GPT-5.4 per-dataset metrics. |
