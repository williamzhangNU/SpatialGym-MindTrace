# MentalRotation FD + ID Debug Todo

> 从 `SpatialGym_IsaacLab/` 目录跑所有命令。本文档自包含，无需打开其他文件。
>
> **进度约定**：Tier A 全绿 = MR FD+ID 验收完成，可解锁其他 task ID-MC 接入。
>
> **字段速查**：`per_env_metrics.jsonl` 中 FD 用 `.action`，ID 用 `.gt_path`；
> `summary.json` 字段（`avg_reward / success_rate / n_invalid_envs`）FD/ID 同名。
>
> **落盘路径**：`<log_dir>/<task>/<model>/run_<ts>/`（FD 和 ID 写同一 log_dir 互不冲突）。

---

## 前置检查（读代码，无需启动 Isaac Lab）

- [x] `SpatialGym-MentalRotation-FD-MC-v0` 和 `SpatialGym-MentalRotation-ID-MC-v0` 均已在 `mental_rotation/__init__.py` 注册
- [x] FD kwargs 含 `task_graph_entry_point` / `dyn_cfg_entry_point` (`ForwardDynamicsMCCfg`) / `vlm_cfg_entry_point` (`VLMForwardDynamicsMCEnvCfg`)
- [x] ID kwargs 含 `task_graph_entry_point` / `dyn_cfg_entry_point` (`InverseDynamicsMCCfg`) / `vlm_cfg_entry_point` (`VLMInverseDynamicsMCEnvCfg`)
- [x] `MentalRotationGraph` 设置了 `action_help`（`ACTION_HELP_TEMPLATE` 常量，与 env 共享）
- [x] `parse_action` 优先用 `extract_answer_tag`，失败回落 task-specific regex
- [x] MR 不暴露 `info["action_failed"]`（rotation 总合法，不应有此字段）

---

## Tier A — 必跑（其它 tier 的前提）

### ☐ A-1  端到端 smoke

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  python scripts/run_dynamics.py --task $task --agent random --headless \
      --save_trajectories --log_dir logs/dbg-smoke \
      env.num_variations=4 env.num_repeats=1 \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
jq '{avg_reward, success_rate, n_invalid_envs}' logs/dbg-smoke/*/*/run_*/summary.json
```

- [x] FD + ID 进程均 exit 0
- [x] 两组 `n_invalid_envs == 0`
- [x] `avg_reward` / `success_rate` 均为合法浮点（非 null / nan）

> 失败先跑 [D-9](#-d-9--pure-python-letter-parse--metrics)，排除 parser/metric bug；再跑 [C-6](#-c-6--超长-path--invalid-剔除) 排查 valid mask。

---

### ☐ A-3  多步 path `→` 拼接

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  python scripts/run_dynamics.py --task $task --agent random --headless \
      --path_length 2 2 --save_trajectories --log_dir logs/dbg-multi \
      env.num_variations=4 env.num_repeats=1 \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
jq -r '.action // .gt_path' logs/dbg-multi/*/*/run_*/per_env_metrics.jsonl
```

- [x] FD：每条 `.action` 恰含 **2 个** `→`（path_length=3 = 3 edge + 2 分隔符）
- [x] ID：每条 `.gt_path` 恰含 **2 个** `→`
- [x] 首尾均不是 `→`

> 失败（0 个 `→` 但无报错）：FD 查 `_rollout_random_paths`，ID 查 `_sample_and_rollout_with_retry`。

---

### ☑ A-7  System prompt grep

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  python scripts/run_dynamics.py --task $task --agent random --headless \
      env.num_variations=1 env.num_repeats=1 \
      --save_trajectories --log_dir logs/dbg-prompt \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
for tag in "Action vocabulary" "inverse-dynamics" "Pick exactly one" "<answer>"; do
  echo -n "$tag: "
  grep -c "$tag" logs/dbg-prompt/*/*/run_*/conversations.jsonl
done
```

- [x] `Action vocabulary` ≥ 1（FD `action_help` 占位符替换正常）
- [x] `inverse-dynamics` 在 ID 文件 ≥ 1、FD 文件 = 0（ID system prompt 模板生效，`VLMInverseDynamicsMCEnvCfg` 已启用；同时是 ID-only discriminator，FD 模板写的是 `forward-dynamics`）
- [x] `Pick exactly one` ≥ 1（`letters / n_choices` 占位符替换正常）
- [x] `<answer>` ≥ 1（`with_answer_tag` / `ANSWER_TAG_INSTRUCTION` 已追加）

---

## Tier B — 统计 / 性能

### ☐ B-2  随机命中率 ≈ 1/(D+1)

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

K·B = 32 envs，噪声容忍 ±0.10：
- [ ] D=1 → success_rate ≈ 0.50
- [ ] D=3 → success_rate ≈ 0.25
- [ ] D=5 → success_rate ≈ 0.17

> 偏离 > 0.10 → distractor 采样或题目打乱有 bug（GT 落固定位置）。

---

### ☐ B-4  多步不增渲染（性能回归，仅 FD）

> ID 固定 2 次渲染/reset，与 D / L 无关，无等价测试。

```bash
for L in 1 5; do
  time python scripts/run_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 \
      --agent random --headless --path_length $L $L --save_trajectories \
      --log_dir logs/dbg-time-$L env.num_variations=2 env.num_repeats=2 \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
jq '.wall_time_s' logs/dbg-time-*/*/*/run_*/metadata.json
```

- [ ] `wall_time(L=5) / wall_time(L=1) < 1.5`

> 比值 ≥ 2× → `_rollout_random_paths` 中间步意外触发渲染。

---

### ☐ B-5  同 seed 复现 + K×B replay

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

# (b) K×B replay：同 variation 的 B 个 repeat 共享 query
python scripts/run_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    env.num_variations=2 env.num_repeats=4 --save_trajectories --log_dir logs/dbg-kb \
    env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
jq -r '"\(.env_idx)\t\(.action)"' logs/dbg-kb/*/*/run_*/per_env_metrics.jsonl | sort -n
```

- [ ] (a) diff 无输出（除 image 路径外）
- [ ] (b) env_idx 0-3 的 action 值完全一致；4-7 共享另一组值

> (a) 非空 → `derive_seed` 链路有 wall-clock/pid 依赖；(b) 不一致 → RNG 没按 `variation_id` 派种。

---

## Tier C — Robustness

### ☐ C-6  超长 path → invalid 剔除

```bash
for task in SpatialGym-MentalRotation-{FD,ID}-MC-v0; do
  python scripts/run_dynamics.py --task $task --agent random --headless \
      --path_length 100 100 --save_trajectories --log_dir logs/dbg-invalid \
      env.num_variations=2 env.num_repeats=2 \
      env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
done
jq '{n_invalid_envs, success_rate}' logs/dbg-invalid/*/*/run_*/summary.json
jq -r '"\(.env_idx)\t\(.valid)"' logs/dbg-invalid/*/*/run_*/per_env_metrics.jsonl | grep false
```

- [ ] `n_invalid_envs > 0`（FD：GT rollout 耗尽；ID：GT retry 或 distractor `MAX_RESAMPLES` 用尽）
- [ ] 至少一行 `valid: false`
- [ ] `success_rate` 仍是 0–1 合法浮点（分母已剔 invalid envs）

---

## Tier D — Offline（隔离 parser / metric，无需 Isaac Lab）

### ☐ D-9  Pure-Python letter parse + metrics

```bash
python <<'PY'
import sys, types, importlib.util, pathlib, re

# (a) letter parse 边界
ROOT = pathlib.Path("source/spatial_gym_core/spatial_gym/core/utils")
spec = importlib.util.spec_from_file_location("answer_tag", ROOT / "answer_tag.py")
at = importlib.util.module_from_spec(spec); spec.loader.exec_module(at)
assert at.extract_answer_tag("<answer>X</answer> mid <answer>Y</answer>") == "Y"  # 取最后一个
assert at.extract_answer_tag("<answer> B </answer>") == "B"                       # 去空白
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

# (b) metrics 剔 invalid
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
load("spatial_gym.core.dynamics.mc.base_metrics", CORE / "dynamics/mc/base_metrics.py")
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

- [ ] 输出 `OK`

> A-1 smoke 失败时先跑此项。失败分支：
> - (a) → regex 退化（如 `[A-Z]+` 让 `"AB"` 匹配）/ `extract_answer_tag` 未取最后一个 / `with_answer_tag` 重复追加
> - (b) → `valid=False` 未从分子分母都剔除

---

## Tier E — ID only

### ☐ E-10  Distractor retry tail

```bash
python scripts/run_dynamics.py --task SpatialGym-MentalRotation-ID-MC-v0 --agent random --headless \
    --num_distractors 5 --path_length 2 2 --save_trajectories --log_dir logs/dbg-retry \
    env.num_variations=4 env.num_repeats=8 \
    env.manifest=assets/data/random_shapes/manifest.json env.difficulty=2
jq '.n_invalid_envs' logs/dbg-retry/*/*/run_*/summary.json
```

- [ ] `n_invalid_envs == 0`（MR 撞 GT 终态概率 < 1/100，retry 足够兜底）

> `> 0` → 诊断 `RandomPathDistractorSampler` 或 `task_graph.sample_action_path` 分布。

---

## 完成标准

| Tier | 验收条件 | 解锁 |
|---|---|---|
| **A 全绿** | A-1 + A-3 + A-7 全过 | 其他 task 的 ID-MC validation 可启动（见 `inverse-mc-plan.md §3.2`） |
| 全部通过 | A + B + C + D + E | MR FD+ID 验收完成，放示例到 `doc/visualizations/{fd,id}-MentalRotation/` |
