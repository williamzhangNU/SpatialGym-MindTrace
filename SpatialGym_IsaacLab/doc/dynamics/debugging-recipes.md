# Dynamics MC 调试 recipes (FD-MC + ID-MC)

> 每节 = 一段 bash + **期望** + **失败**。从 `SpatialGym_IsaacLab/` 跑。
>
> **FD/ID 同跑**：10 条 recipe 里 5 条（#1/#2/#3/#5/#7）走 bash `{FD,ID}` brace expansion，单 bash block 把两种 form 跑完，单 jq 校验，FD/ID 同步进度零额外开销。只想跑一种就把 `{FD,ID}` 改成 `FD` 或 `ID`。
>
> **CLI**：`scripts/run_dynamics.py --task <gym_id> --agent {random,api} [--num_distractors N] [--path_length MIN MAX] --save_trajectories --log_dir DIR [--log_image_envs N]`；Hydra 覆盖 `env.xxx=val` / `agent.xxx=val`（如 `env.seed=42`）。
>
> **字段差异**：`per_env_metrics.jsonl` 中 FD 用 `.action`、ID 用 `.gt_path`；`acc_*` 前缀 FD = `action_name`、ID = `gt_path_name`；其它字段（`env_idx / valid / success / summary.json` 标量）同名。
>
> **落盘 glob**：`<log_dir>/*/*/run_*/<file>`（4 段 `log_dir / task / model / run_ts`，FD 和 ID 写同一 `log_dir` 互不冲突）。

## Recipe 速查

| Tier | # | Form | Recipe | 何时跑 |
|---|---|---|---|---|
| **A 必跑** | 1 | FD+ID | 端到端 smoke | 任何改动后第一项；不绿其它都没意义 |
| A | 3 | FD+ID | 多步 path `→` 拼接 | 跑 `--path_length > 1` 之前 |
| A | 7 | FD+ID | System prompt grep | VLM 回不出字母 / 乱码 |
| A | 8 | FD | action_failed envs 剔 | 含非法动作的 task（PT/SR/CR） |
| **B 统计 / 性能** | 2 | FD+ID | 随机命中率 ≈ 1/(D+1) | distractor 采样 / 题目打乱 |
| B | 4 | FD | 多步不增渲染 (perf) | 大 path_length 反常慢 |
| B | 5 | FD+ID | seed 复现 + K×B replay | 复现实验 / GRPO 前 |
| **C Robustness** | 6 | FD | 超长 path → invalid 剔（PT） | 改 reset / valid mask 后 |
| **D Offline** | 9 | FD+ID | Pure-python letter + metrics | 不开 Isaac Lab 隔离 parser / metric bug |
| **E ID-only** | 10 | ID | Distractor retry tail | ID 新 task 接入后健康检查 |

**Quick paths**

- **新 task 接入** (FD 或 ID register 之后)：A 全跑 → 加 #10（如果是 ID 新 task）
- **smoke 失败**：#1 → #9（隔离 parser/metric）→ #6（valid mask）
- **统计数字反常**：#2 → #5（采样 vs 确定性）

## Assignment

每 task 的 FD/ID 调试由 owner 负责（task ↔ owner 映射 + ID 接入 todo 见 [../assignments.md](../assignments.md) 每位的 "Deferred" 段）。**Tier A 全绿** = 该 task 该 form 验收完成；之后按 [../visualizations.md](../visualizations.md) 在 `doc/visualizations/{fd,id}-<task>/` 放示例。

| Task | FD gym id | ID gym id |
|---|---|---|
| MentalRotation | `SpatialGym-MentalRotation-FD-MC-v0` | `SpatialGym-MentalRotation-ID-MC-v0` ✓ |
| PerspectiveTaking | `SpatialGym-PerspectiveTaking-FD-MC-v0` | TBD |
| ActiveClosure | `SpatialGym-ActiveClosure-FD-MC-v0` | TBD |
| CameraRelocalization | `SpatialGym-CameraRelocalization-FD-MC-v0` | TBD |
| SpatialRelation | `SpatialGym-SpatialRelation-FD-MC-v0` (待重写) | TBD |
| NovelPathDiscovery | `SpatialGym-NovelPathDiscovery-FD-MC-v0` (未注册) | — |

Recipe #9（pure-Python，无需 isaaclab）由 dynamics 模块作者维护，不分配到 task owner。

---

## 1. [FD+ID] 端到端 smoke

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  python scripts/run_dynamics.py --task $task --agent random --headless \
      --save_trajectories --log_dir logs/dbg-smoke \
      env.num_variations=2 env.num_repeats=2 \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
jq '{avg_reward, success_rate, n_invalid_envs}' logs/dbg-smoke/*/*/run_*/summary.json
```

**期望**：两组 jq 输出 `n_invalid_envs == 0`、`avg_reward / success_rate` 合法浮点；进程 exit 0。
**失败**：先跑 #9 隔离 letter / metric bug。

---

## 2. [FD+ID] 随机命中率 ≈ 1/(D+1)

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  for D in 1 3 5; do
    python scripts/run_dynamics.py --task $task --agent random --headless \
        --num_distractors $D --save_trajectories --log_dir logs/dbg-rand-D$D \
        env.num_variations=4 env.num_repeats=8 \
        env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
  done
done
jq '.success_rate' logs/dbg-rand-D*/*/*/run_*/summary.json
```

**期望**：D=1 ≈ 0.50, D=3 ≈ 0.25, D=5 ≈ 0.17（K·B=32 envs 噪声 ±0.10 内）。
**失败**：偏离 → distractor 采样 / 题目打乱有 bug（GT 落固定位置）。

---

## 3. [FD+ID] 多步 path：`→` 拼接

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  python scripts/run_dynamics.py --task $task --agent random --headless \
      --path_length 3 3 --save_trajectories --log_dir logs/dbg-multi \
      env.num_variations=2 env.num_repeats=2 \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
jq -r '.action // .gt_path' logs/dbg-multi/*/*/run_*/per_env_metrics.jsonl
```

**期望**：每行恰含 2 个 `→`（length 3 = 3 edge 名 + 2 分隔符）；首尾不是 `→`。
**失败**：0 `→` 但无报错 → multi-step edge 没累进 path（FD `_rollout_random_paths` / ID `_sample_and_rollout_with_retry`）。

---

## 4. [FD] (可选) 多步不增渲染（性能回归）

> ID 固定 2 渲染/reset 与 D / L 无关，无等价测试。

```bash
for L in 1 5; do
  time python scripts/run_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 \
      --agent random --headless --path_length $L $L --save_trajectories \
      --log_dir logs/dbg-time-$L env.num_variations=2 env.num_repeats=2 \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
jq '.wall_time_s' logs/dbg-time-*/*/*/run_*/metadata.json
```

**期望**：`wall_time(L=5) / wall_time(L=1) < 1.5`。
**失败**：比值 ≥ 2× → `_rollout_random_paths` 中间步意外触发渲染。

---

## 5. [FD+ID] 同 seed 复现 + K×B replay

```bash
# (a) seed 复现：同 seed 两次跑应字节相同
for run in 1 2; do
  for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
    python scripts/run_dynamics.py --task $task --agent random --headless \
        env.seed=42 env.num_variations=2 env.num_repeats=2 \
        --save_trajectories --log_dir logs/dbg-seed$run \
        env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
  done
done
diff <(jq -c . logs/dbg-seed1/*/*/run_*/conversations.jsonl) \
     <(jq -c . logs/dbg-seed2/*/*/run_*/conversations.jsonl)

# (b) K×B replay：B 个 repeat 共享 query（env_idx 0-3 同 variation、4-7 同另一）
python scripts/run_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    env.num_variations=2 env.num_repeats=4 --save_trajectories --log_dir logs/dbg-kb \
    env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
jq -r '"\(.env_idx)\t\(.action)"' logs/dbg-kb/*/*/run_*/per_env_metrics.jsonl | sort -n
```

**期望**：(a) diff 输出为空（除 image 路径外）；(b) env_idx 0-3 字段值完全一致、4-7 共享另一值。
**失败**：(a) → `derive_seed` 链路有 wall-clock / pid 依赖；(b) → RNG 没按 `variation_id` 派种。

---

## 6. [FD] 超长 path → invalid envs 剔除

> 用 PT（rotations 全合法的 MR 触发不了 invalid）。ID 等同测试随 PT-ID 上线一并跑（见 [README.md §6](README.md#6-下一步按依赖顺序)）。

```bash
python scripts/run_dynamics.py --task SpatialGym-PerspectiveTaking-FD-MC-v0 --agent random --headless \
    --path_length 100 100 --save_trajectories --log_dir logs/dbg-invalid \
    env.num_variations=2 env.num_repeats=2
jq '{n_invalid_envs, success_rate}' logs/dbg-invalid/*/*/run_*/summary.json
jq -r '"\(.env_idx)\t\(.valid)"' logs/dbg-invalid/*/*/run_*/per_env_metrics.jsonl | grep false
```

**期望**：`n_invalid_envs > 0`；`success_rate` 仍是 0–1 浮点（分母剔了 invalid）；至少一行 `valid: false`。
> FD invalid 来源：GT rollout 触发 action_failed / terminated。
> ID invalid 来源（PT-ID 上线后）：GT retry 用尽 或 distractor MAX_RESAMPLES 用尽。

---

## 7. [FD+ID] System prompt grep

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  python scripts/run_dynamics.py --task $task --agent random --headless \
      env.num_variations=1 env.num_repeats=1 \
      --save_trajectories --log_dir logs/dbg-prompt \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
for tag in "Action vocabulary" "forward-dynamics" "inverse-dynamics" "Pick exactly one" "<answer>"; do
  echo -n "$tag: "
  grep -c "$tag" logs/dbg-prompt/*/*/run_*/conversations.jsonl
done
```

输出每行末尾两个数字 = `FD-MC 文件 : ID-MC 文件`（glob 顺序：FD-MC 先于 ID-MC）。

**期望**：
- `Action vocabulary`: `1 : 1`（共享 —— `action_help` 在两个 form 都被 `base_vlm.get_system_prompt` 注入）
- `forward-dynamics`: `≥1 : 0`（仅 FD cfg 模板有该词）
- `inverse-dynamics`: `0 : ≥1`（仅 ID cfg 模板有该词；template 用小写连字符形式，case-sensitive grep 必须匹配此字面量）
- `Pick exactly one`: `1 : 1`
- `<answer>`: `1 : 1`

**失败定位**：
- `Action vocabulary` = 0 → `action_help` 占位符没替换（或 task_graph 没设 `action_help`）
- `forward-dynamics` = 0 in FD 文件 → `VLMForwardDynamicsMCEnvCfg` 没生效
- `inverse-dynamics` = 0 in ID 文件 → `VLMInverseDynamicsMCEnvCfg` 没生效
- `Pick exactly one` = 0 → `letters / n_choices` 占位符没替换
- `<answer>` = 0 → `with_answer_tag` / `ANSWER_TAG_INSTRUCTION` 没追加

---

## 8. [FD] action_failed envs 被剔除

> 含"非法动作"概念的 task（PT 越界 el / SR 重复占位 / CR blocked move）。MR 不需要。
> ID 同理（GT retry / distractor MAX_RESAMPLES 用尽 → `valid=False`），但 PT/CR/SR-ID 还没注册，等 [README.md §6](README.md#6-下一步按依赖顺序) 落地后照搬 task id 即可。

```bash
python scripts/run_dynamics.py --task SpatialGym-PerspectiveTaking-FD-MC-v0 --agent random --headless \
    --path_length 5 5 --save_trajectories --log_dir logs/dbg-fail \
    env.num_variations=2 env.num_repeats=4
jq '{n_invalid_envs, success_rate}' logs/dbg-fail/*/*/run_*/summary.json
jq -r '"\(.env_idx)\t\(.valid)"' logs/dbg-fail/*/*/run_*/per_env_metrics.jsonl | grep false
```

**期望**：`n_invalid_envs > 0`；至少一行 `valid: false`；`success_rate` 仍是 0–1 浮点（分母 = `num_envs - n_invalid_envs`）。
**失败**：`valid` 全 true → task 没暴露 `info["action_failed"]`（PT 应 `is_el & ~valid`、SR 在 `_pre_physics_step` 设置、CR 把 `_move_blocked` 写进 `_step_info`）。

---

## 9. [FD+ID] Pure-python: letter parse + metrics 剔 invalid（无需 Isaac Lab）

`from spatial_gym.core...` 会触发 isaaclab 导入；用 `spec_from_file_location` 加载纯 Python 模块、stub `core.vlm_env` 绕过整条 isaaclab 依赖链。一个 heredoc 同时跑 (a) letter parser + (b) metrics invalid drop。

```bash
python <<'PY'
import sys, types, importlib.util, pathlib, re

# --- (a) letter parse 边界（mc/letter.py 内联 regex） ---
ROOT = pathlib.Path("source/spatial_gym_core/spatial_gym/core/utils")
spec = importlib.util.spec_from_file_location("answer_tag", ROOT / "answer_tag.py")
at = importlib.util.module_from_spec(spec); spec.loader.exec_module(at)
assert at.extract_answer_tag("<answer>X</answer> mid <answer>Y</answer>") == "Y"  # 取最后一个
assert at.extract_answer_tag("<answer> B </answer>") == "B"  # 去空白
assert at.extract_answer_tag("no tag") is None
assert at.with_answer_tag("use <answer>X</answer>") == "use <answer>X</answer>"  # 已含不追加
LETTER_RE = re.compile(r"\b([A-Z])\b")
def parse(t, letters):
    if not t: return None
    for src in (at.extract_answer_tag(t), t):
        if not src: continue
        tok = src.strip().upper()
        if tok in letters: return tok
        for m in LETTER_RE.finditer(src):
            if m.group(1) in letters: return m.group(1)
    return None
for inp, want in [("A","A"),("The answer is C.","C"),("AB",None),("Z",None),("<answer>D</answer>","D")]:
    assert parse(inp, list("ABCD")) == want, (inp, want)

# --- (b) metrics 剔 invalid（BaseDynamicsMCMetrics 共享逻辑） ---
CORE = pathlib.Path("source/spatial_gym_core/spatial_gym/core")
for n in ("spatial_gym", "spatial_gym.core", "spatial_gym.core.dynamics",
         "spatial_gym.core.dynamics.mc", "spatial_gym.core.dynamics.forward_mc"):
    sys.modules[n] = types.ModuleType(n)
fake = types.ModuleType("spatial_gym.core.vlm_env"); fake.NOOP = "noop"
sys.modules["spatial_gym.core.vlm_env"] = fake
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod); return mod
load("spatial_gym.core.metrics", CORE / "metrics.py")
bm = load("spatial_gym.core.dynamics.mc.base_metrics", CORE / "dynamics/mc/base_metrics.py")
sys.modules["spatial_gym.core.dynamics.mc"].BaseDynamicsMCMetrics = bm.BaseDynamicsMCMetrics  # mc stub 是空 ModuleType，必须显式 re-export 才能让 forward_mc/metrics.py 的 `from ..mc import` 找到
fd = load("spatial_gym.core.dynamics.forward_mc.metrics", CORE / "dynamics/forward_mc/metrics.py")
r = fd.ForwardDynamicsMCMetrics().compute(
    [[{"success": True}], [{"success": False}], [{"success": True}]],
    episode_info={"valid": [False, True, True], "action_name": ["x", "y", "y"]},
)
assert r.scalars["n_invalid_envs"] == 1
assert r.scalars["success_rate"] == 0.5
assert r.scalars["acc_y"] == 0.5
print("OK")
PY
```

**期望**：`OK`。
**失败**：
- (a) → letter regex 退化（如 `[A-Z]+` 让 `"AB"` 匹配）/ `extract_answer_tag` 不取最后一个 / `with_answer_tag` 重复追加
- (b) → metrics 没把 `valid=False` 从分子分母都剔

---

## 10. [ID] (可选) Distractor retry tail 健康检查

MR 上 D=5 / L=2 应近 0 invalid（撞 GT 概率 < 1/100）。action 词表小的 task（PT/AC/CR）后续上线后用此 recipe 监控。

```bash
python scripts/run_dynamics.py --task SpatialGym-MentalRotation-ID-MC-v0 --agent random --headless \
    --num_distractors 5 --path_length 2 2 --save_trajectories --log_dir logs/dbg-retry \
    env.num_variations=4 env.num_repeats=8 \
    env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
jq '.n_invalid_envs' logs/dbg-retry/*/*/run_*/summary.json
```

**期望**：MR 上 `n_invalid_envs == 0`。
**失败**：> 0 → distractor sampler 撞 GT / 重名概率高于预期，诊断 `RandomPathDistractorSampler` 或 `task_graph.sample_action_path` 分布。
