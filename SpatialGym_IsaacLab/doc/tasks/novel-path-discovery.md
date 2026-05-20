# Novel Path Discovery — `SpatialGym-NovelPathDiscovery-v0` (@jingwen)

> 通用 checklist 先看 [README.md](README.md)。预处理见 [../assets.md](../assets.md)（NPD section under 4. environmental tasks，与 CR 共享 phase-1）。示例见 [../visualizations.md](../visualizations.md)。

## 通用静态检查

读源码 / manifest 确认（不跑 episode）：

- [x] `move_forward [N]` / `turn_left` / `turn_right` / `turn_back` 经 `ACTION_RE` parse —— 大小写无关；`move_forward` 的乘数无符号、默认 1；`turn_*` **拒绝** multiplier（`turn_left 3` → parse fail）
- [x] **NPD 没有 `done` action** —— Goal cell entry 自动 terminate (`_goal_entered` latched flag in `_get_dones`)
- [x] **Action sequence per turn**：每 turn 接受 `,` / `，` (U+FF0C) 分隔的多 token，K ≤ `K_MAX=25`；env action_space = `2 × K_MAX = 50`（`(act_idx, mult)` 对的 flat tensor）
- [x] Manifest 必须 single-dataset —— mixed `dataset_type` 触发 env init 报错；用 NPD `run_preprocess.sh` 产出的 per-dataset manifest（`manifest_npd_{interioragent,internscenes-gen,scenesmith}.json`）
- [x] Manifest entry 必须有 `difficulty_counts`；若 `d{difficulty} <= 0` env init 报错（mirror CR）
- [x] Lighting 依 `dataset_type`：跟 CR 共用 `configure_lighting`（interioragent 自带光；internscenes-gen + dome + distant；scenesmith + dome + per-env point）
- [x] **Parse fail**：任一 token 不匹配 `ACTION_RE` → 整 turn `{"action": None}`、回落 NOOP（all-or-nothing）
- [x] **Action failed**：`move_forward [N]` 任一 sub-step 被挡 → 整 multi-step 回滚 + `info["action_failed"]=True`（CR-asymmetric all-or-nothing for blocked, per `apply_forward_tensor(check_goal=True)`）
- [x] **Goal-entry partial walk**：`move_forward N` mid-step 落入 goal cell → 截断在 goal cell，`walked_cells` 计入到那一步（NPD-asymmetric vs CR's all-or-nothing revert）
- [x] **Max step (per-pair)**：`max_step = ⌈0.85 · L_demo⌉` 在 `_reset_idx` 写入 `self._max_step[i]`；truncation 当 `_step_count >= _max_step`
- [x] **`episode_info()['per_env']`** 含 `goal_pos / goal_yaw_idx / L_opt / L_demo / max_step`，长度 = `num_envs`
- [x] **`task_settings()`** emit `expected_orchestrator_max_turns: 25` —— smoke 命令必须显式 `--max_turns 25`（默认 10 会过早 truncate 多 turn episode）

---

## 1. Smoke + K demo keyframes (turn 0) + per-pair `max_step` + K×B replay

```bash
for d in 1 2 3; do
  python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
      --agent random --headless --max_turns 25 \
      env.difficulty=$d env.num_variations=2 env.num_repeats=4 \
      env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_npd_interioragent.json \
      --save_trajectories --log_image_envs 2 --log_dir logs/npd-d$d
done
```

**看哪里**：`logs/npd-d*/*/*/run_*/{images/, trajectories.jsonl, summary.json}`。

**期望**：
- [x] step 0 obs 含 **K 张 demo keyframe** (K ∈ [7, 17] per scene)，每张 caption 该 keyframe 对应的 atomic action；turn ≥ 1 obs 只暴露 **CURRENT** view
- [x] 同 variation 的 B=4 个 repeat 共享 `episode_info`（同 `(init, waypoint, goal)` triple；同 `L_opt` / `L_demo` / `max_step`）；按 variation 分组后每组 episode_info 唯一
- [x] truncation 上限 = 该 env 的 `max_step = ⌈0.85 · L_demo⌉`（不是 cfg `max_episode_steps=25`）；未在 `max_step` 内 goal-entry 的 env：`summary` 中 `success=False`
- [x] `episode_info['per_env'][i]` 含 `goal_pos`（米单位）/ `goal_yaw_idx` / `L_opt` / `L_demo` / `max_step`

## 2. Multi-action sequence per turn + parse-fail all-or-nothing

```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent random --headless --max_turns 25 \
    env.difficulty=2 env.num_variations=4 env.num_repeats=2 \
    env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_npd_interioragent.json \
    --save_trajectories --log_dir logs/npd-multi
```

**期望**：
- [x] `trajectories.jsonl` 至少 1 turn 含 ≥ 2 个 action 的 sequence（e.g. `"move_forward 2, turn_left"`），逗号分隔
- [x] 偶尔出现全角逗号 `，` (U+FF0C) 也能被 parse（`TOKEN_SEP_RE = [,，]`）
- [x] 任一 token 不合 grammar（e.g. `turn_left 3` 带 multiplier） → 整 turn NOOP；`extras["walked_cells"]=0`、`extras["turn_count"]+=1`、`_step_count` 不增；非 `action_failed`（parse fail ≠ blocked）
- [x] K_MAX 截断：实际不会触发（`L_demo ≤ 21` 保证 reachable reply ≤ 25 atomic），但 K > 25 时 `_parse_sequence` 返回 None → 整 turn NOOP

## 3. Blocked move (all-or-nothing) + goal-cell partial walk

```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent random --headless --max_turns 25 \
    env.difficulty=1 env.num_variations=4 env.num_repeats=2 \
    env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_npd_interioragent.json \
    --save_trajectories --log_image_envs 4 --log_dir logs/npd-block
```

**期望**：
- [x] 出现 blocked `move_forward N`：env 原地不动；`info["action_failed"]=True`；下 turn `format_observation` 文本含 `"Failed: ..."` 段；该 sub-step 之后**剩余整个 turn 的 sequence 全部 abort**（同 turn 后续 token 不执行）
- [x] `move_forward N` 任一 sub-step 被挡 → 全步回滚至 token 开始前的 cell（`apply_forward_tensor(check_goal=True)` all-or-nothing for blocked branch）
- [x] `move_forward N` 走到第 k < N 步进入 goal cell → 截断在 goal cell，`walked_cells += k+1`，`_goal_entered=True`，turn 后续 token 不执行；**partial walk**（不是 all-or-nothing for goal-entry branch）
- [x] 4 cardinal yaw round-trip：`turn_left` 后 `turn_right` 回到原 yaw；`turn_back` 翻转 180°

## 4. 自动 terminate on goal cell entry (NPD has no `done` action) + score 公式

```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent random --headless --max_turns 25 \
    env.difficulty=1 env.num_variations=8 env.num_repeats=1 \
    env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_npd_interioragent.json \
    --save_trajectories --log_dir logs/npd-goal
```

**期望**：
- [x] Goal entry 自动 terminate —— `_goal_entered` latched flag 在 `_get_dones` 返回 `terminated = self._goal_entered.clone()`（clone 避免 auto-reset 清除 success）
- [x] success 当且仅当 agent 进入 goal **cell**（不检 yaw）—— NPD 的 goal-check 是 cell-only
- [x] `summary.json` 的 `score` 字段 = `success × min(L_opt / used_steps, 1.0) × 1 / (1 + 0.05 · (turn_count − 1))`；`used_steps` 是 `walked_cells` 累加，`turn_count` 是 turn 数（含 NOOP / parse-fail turn 都+1）

## 5. K demo keyframe budget + `K_MAX_KEYFRAMES=22` boundary

```bash
python scripts/evaluate.py --task SpatialGym-NovelPathDiscovery-v0 \
    --agent random --headless --max_turns 25 \
    env.difficulty=3 env.num_variations=4 env.num_repeats=1 \
    env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_npd_interioragent.json \
    --save_trajectories --log_image_envs 4 --log_dir logs/npd-kmax
```

**期望**：
- [x] `_get_observations` 返回 `(N, K_MAX_KEYFRAMES + 1, H, W, 3) uint8` = `(N, 23, …)`；turn 0 切片 [0:K_count]（K_count 来自 demo），turn ≥ 1 切 [K_MAX:K_MAX+1]（仅 CURRENT）
- [x] `K_count > K_MAX_KEYFRAMES` → `_reset_idx` defensive raise（27,921 pair 离线扫描 max K=17 < 22，runtime 不应触发）

---

## NPD vs CR 关键差异速查

| 维度 | CR | NPD |
|---|---|---|
| Action vocab | 4 nav + `done` | 4 nav（**无 `done`**） |
| Action per turn | 1 个 | 1..K_MAX 个 sequence |
| 终止 | `done` action OR cell+yaw match | Goal **cell** entry（不检 yaw） |
| `max_step` | `DIFFICULTY_MAX_STEPS[d]` 固定（15/20/30） | per-pair `⌈MAX_STEP_RATIO · L_demo⌉`（动态） |
| Turn 0 obs | INIT + GOAL 两张图 | K demo keyframes（**有 demo phase**） |
| Blocked semantics | all-or-nothing revert | all-or-nothing revert (asymmetric vs goal-entry) |
| Goal-entry semantics | n/a（done 显式） | **partial walk**（mid-step 进 goal cell 即截断在 goal） |
| Orchestrator `max_turns` | 框架默认 10 | **必须 `--max_turns 25`** |

实现细节见 `source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/` 中的代码注释（`novel_path_discovery_env.py` interaction loop + `constants.py` 锁定参数）。
