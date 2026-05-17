# Forward Dynamics 调试 recipes

> 每节一条 `bash` 命令 + 看哪里 / 期望什么。挑一条跑、看结果。
> 全部命令从 `SpatialGym_IsaacLab/` 运行；以 `SpatialGym-MentalRotation-FD-MC-v0` 为示例 task。

## Assignment

每个 task 的 FD-MC 调试由该 task 的 owner 负责。Owner 跑通 recipe #1 / #3 / #10 / #11 后按 [../visualizations.md](../visualizations.md) 在 `doc/visualizations/fd-<task>/` 放示例。

| Task | FD gym id | Owner |
|---|---|---|
| MentalRotation | `SpatialGym-MentalRotation-FD-MC-v0` | @zhuangzhe |
| PerspectiveTaking | `SpatialGym-PerspectiveTaking-FD-MC-v0` | @zhuangzhe |
| ActiveClosure | `SpatialGym-ActiveClosure-FD-MC-v0` | @pingyue |
| CameraRelocalization | `SpatialGym-CameraRelocalization-FD-MC-v0` | @jingwen |
| SpatialRelation | `SpatialGym-SpatialRelation-FD-MC-v0` (待重写) | @zhuangzhe — 见 [../pending-tasks.md](../pending-tasks.md) |
| NovelPathDiscovery | `SpatialGym-NovelPathDiscovery-FD-MC-v0` (未注册) | @jingwen — 见 [../pending-tasks.md](../pending-tasks.md) |

Recipe #8 / #9（pure-Python 单测，不依赖 isaaclab）由 dynamics 模块作者共同维护，不分配到 task owner。
> 已注册的 FD-MC task ids（recipe #1-3 #10 #11 通用、把 `--task` 换成下面任一即可）：
>   - `SpatialGym-MentalRotation-FD-MC-v0`
>   - `SpatialGym-PerspectiveTaking-FD-MC-v0`
>   - `SpatialGym-ActiveClosure-FD-MC-v0`
>   - `SpatialGym-SpatialRelation-FD-MC-v0`
>   - `SpatialGym-CameraRelocalization-FD-MC-v0`
>
> `run_forward_dynamics.py` 暴露 `--num_distractors`、`--path_length MIN MAX`、`--save_trajectories --log_dir <dir>`、`--log_image_envs N`，以及 Hydra 风格 `env.xxx=val` / `agent.xxx=val` 覆盖（如 `env.seed=42`）。
>
> **结果优先从落盘文件读**。带 `--save_trajectories --log_dir <dir>` 时，orchestrator 在 `<dir>/<task>/<model>/run_<ts>/` 下生成：
> - `summary.json` — 全部 `[RESULTS]` 标量（`avg_reward` / `success_rate` / `n_invalid_envs` / `acc_<action>`）
> - `per_env_metrics.jsonl` — 每个 env 一行（`env_idx` / `valid` / `action` / `success` / ...）
> - `trajectories.jsonl` — 每 env 的逐 turn 记录
> - `conversations.jsonl` — 完整 system/user/assistant 对话
> - `metadata.json` — task / agent_cfg / 时间戳 / `wall_time_s`
> - `images/` — 渲染 PNG（受 `--log_image_envs` 限制）
>
> 每个 recipe 的"看哪里"以落盘文件 + `jq` 为首选；stdout 的 `[RESULTS]` 块作为 fallback。
> 落盘路径有 4 段（log_dir / task / model / run_ts），所以 glob 用 `<log_dir>/*/*/run_*/<file>`。

---

## 1. 端到端 smoke

```bash
python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    --save_trajectories --log_dir logs/dbg-smoke \
    env.num_variations=2 env.num_repeats=2
jq '{avg_reward, success_rate, n_invalid_envs}' logs/dbg-smoke/*/*/run_*/summary.json
```

**看哪里**：上面 `jq` 输出（首选）；fallback 看 stdout 末尾 `[RESULTS]` 块。
**期望**：`avg_reward / success_rate` 为合法浮点数；`n_invalid_envs == 0`；至少出现一个 `acc_<action_name>`；进程 exit 0。

---

## 2. 随机 agent 命中率 ≈ 1/(D+1)

```bash
for D in 1 3 5; do
  python scripts/run_forward_dynamics.py \
      --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
      --num_distractors $D --save_trajectories --log_dir logs/dbg-rand-D$D \
      env.num_variations=4 env.num_repeats=8
done
jq '.success_rate' logs/dbg-rand-D*/*/*/run_*/summary.json
```

**看哪里**：上面 `jq` 的 3 个数（首选）；fallback 看每次 stdout 的 `Success Rate`。
**期望**：`D=1 ≈ 0.50`，`D=3 ≈ 0.25`，`D=5 ≈ 0.17`（K·B=32 envs 噪声 ±0.10 内）。明显偏离说明 distractor 采样 / 题目打乱有 bug（GT 落在固定位置）。

---

## 3. 多步 path：`action.name` 用 `→` 拼接

```bash
python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    --path_length 3 3 --save_trajectories --log_dir logs/dbg-multi \
    env.num_variations=2 env.num_repeats=2
jq -r '.action' logs/dbg-multi/*/*/run_*/per_env_metrics.jsonl
```

**看哪里**：上面 `jq` 输出（`action` 字符串只在落盘文件里，没有 stdout fallback）。
**期望**：每行恰含 2 个 `→`（length 3 = 3 个 edge 名 + 2 个分隔符）；首尾不是 `→`。如果只有 0 个 `→` 但运行无报错，说明 `_rollout_random_paths` 没把多步 edge 累进 `chosen_edges`。

---

## 4. D + 2 渲染数（性能 + 正确性）

多步不应增加渲染次数。多步比单步显著变慢说明 capture 时机错了。

```bash
time python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    --path_length 1 1 --save_trajectories --log_dir logs/dbg-time-1 \
    env.num_variations=2 env.num_repeats=2
time python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    --path_length 5 5 --save_trajectories --log_dir logs/dbg-time-5 \
    env.num_variations=2 env.num_repeats=2
jq '.wall_time_s' logs/dbg-time-{1,5}/*/*/run_*/metadata.json
```

**看哪里**：上面 `jq` 的两个 `wall_time_s`（首选 — 只算 orchestrator，不含 AppLauncher 启动开销）；fallback 看两次 `time` 的 `real`。
**期望**：`wall_time_5 / wall_time_1 < 1.5`（多 4 次 `env.step`，但 `_capture_images` 仍只调用 D+2 次）。比值 ≥ 2× 说明 `_rollout_random_paths` 中间步意外触发了相机 readout。

---

## 5. 同 seed 复现

```bash
for run in run1 run2; do
  python scripts/run_forward_dynamics.py \
      --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
      env.seed=42 env.num_variations=2 env.num_repeats=2 \
      --save_trajectories --log_dir logs/dbg-$run
done
diff <(jq -c . logs/dbg-run1/*/*/run_*/conversations.jsonl) \
     <(jq -c . logs/dbg-run2/*/*/run_*/conversations.jsonl)
```

**看哪里**：上面 `diff` 输出（per-turn 内容只在落盘文件里，没有 stdout fallback）。
**期望**：完全为空（除 image 路径外的全部 turn 内容一致）。非空说明 `derive_seed` 链路某处依赖了 wall-clock / process-id。

---

## 6. K×B replay：B 个 repeat 共享 query

```bash
python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    env.num_variations=2 env.num_repeats=4 \
    --save_trajectories --log_dir logs/dbg-kb
jq -r '"\(.env_idx)\t\(.action)"' logs/dbg-kb/*/*/run_*/per_env_metrics.jsonl | sort -n
```

**看哪里**：上面 `sort` 输出按 env_idx 排序的 8 行（`env_idx` / `action` 只在落盘文件里，没有 stdout fallback）。
**期望**：env_idx 0–3（variation 0 的 4 个 repeat）`action` 字符串完全一致；env_idx 4–7（variation 1）共享另一个值。两组若混了说明 RNG 没按 `variation_id` 派种。

---

## 7. 超长 path → invalid envs 被剔除

```bash
python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    --path_length 100 100 --save_trajectories --log_dir logs/dbg-invalid \
    env.num_variations=2 env.num_repeats=2
jq '{n_invalid_envs, success_rate}' logs/dbg-invalid/*/*/run_*/summary.json
jq -r '"\(.env_idx)\t\(.valid)"' logs/dbg-invalid/*/*/run_*/per_env_metrics.jsonl
```

**看哪里**：上面两条 `jq`（首选）；fallback 看 stdout 的 `Invalid envs (dropped)` 行。
**期望**：`n_invalid_envs > 0`（具体取决于 `max_episode_steps`）；`success_rate` 仍是合法 0–1 浮点数（metric 在分母里剔了 invalid envs，没除 0）；`per_env_metrics.jsonl` 至少一行 `valid: false`。

---

## 8. Answer-tag + letter 解析边界（无需 Isaac Lab）

直接 `from spatial_gym.core...` 会触发 `core/utils/__init__.py` → `usd.py` → `import isaaclab` →
`ModuleNotFoundError: No module named 'carb'`。这里用 `spec_from_file_location` 按文件加载
纯 Python 的 `answer_tag.py`，并把 `_parse_letter` 的 regex 内联（vlm.py 整模块依赖太重，
不值得为单测拉起来）。

```bash
python <<'PY'
import importlib.util, pathlib, re
ROOT = pathlib.Path("source/spatial_gym_core/spatial_gym/core/utils")
spec = importlib.util.spec_from_file_location("answer_tag", ROOT / "answer_tag.py")
at = importlib.util.module_from_spec(spec); spec.loader.exec_module(at)

# extract_answer_tag: 取最后一个 <answer>...</answer>，内外空白都剥掉
assert at.extract_answer_tag("<answer>A</answer>") == "A"
assert at.extract_answer_tag("foo <answer> B </answer> bar") == "B"
assert at.extract_answer_tag("<answer>X</answer> mid <answer>Y</answer>") == "Y"
assert at.extract_answer_tag("no tag here") is None
assert at.extract_answer_tag("") is None

# with_answer_tag: 模板已含 <answer> 时 NOT 追加（让 task 可 opt-out / 自定义）
assert "answer tags" in at.with_answer_tag("do task")
assert at.with_answer_tag("use <answer>X</answer>") == "use <answer>X</answer>"

# _parse_letter 行为（regex 与 forward_mc/vlm.py 内联一致）
LETTER_RE = re.compile(r"\b([A-Z])\b")
def parse_letter(text, letters):
    if not text: return None
    for src in (at.extract_answer_tag(text), text):
        if not src: continue
        token = src.strip().upper()
        if token in letters: return token
        for m in LETTER_RE.finditer(src):
            if m.group(1) in letters: return m.group(1)
    return None

ls = list("ABCD")
cases = [("A","A"),("The answer is C.","C"),("hello",None),("AB",None),("",None),("Z",None),
         ("<answer>D</answer>","D"),("noise <answer> b </answer>","B"),
         ("<answer>X</answer> then <answer>C</answer>","C")]
for inp, want in cases:
    got = parse_letter(inp, ls)
    assert got == want, (inp, got, want)
print("OK")
PY
```

**看哪里**：stdout（pure-Python 单测，无落盘）。
**期望**：`OK`。失败定位：
- `extract_answer_tag` → 取首个 / 不去空白都会让 `extract_answer_tag("<answer>X</answer> mid <answer>Y</answer>")` 不返回 `Y`
- `with_answer_tag` → 模板已含 `<answer>` 时仍重复追加，prompt 多一段冗余
- `parse_letter` → letter regex 退化（如 `[A-Z]+` 会让 `"AB"` 匹配上）

---

## 9. Metrics 剔除 invalid（无需 Isaac Lab）

`forward_mc/metrics.py` 走 `from ...metrics import ...`，触发 `core/metrics.py` →
`core/vlm_env.py` → `core/utils/__init__.py` → `usd.py` → carb。绕法：用
`spec_from_file_location` 加载，并提前把 `core.vlm_env` stub 成只暴露 `NOOP` 的空模块
（`core/metrics.py` 唯一用的就是它），就跳过整条 isaaclab 依赖链。

```bash
python <<'PY'
import sys, types, importlib.util, pathlib
CORE = pathlib.Path("source/spatial_gym_core/spatial_gym/core")

# 用空 package + 假 vlm_env 顶替，跳过真 utils/__init__.py 触发的 isaaclab 导入
for name in ("spatial_gym", "spatial_gym.core",
             "spatial_gym.core.dynamics", "spatial_gym.core.dynamics.forward_mc"):
    sys.modules[name] = types.ModuleType(name)
fake_vlm_env = types.ModuleType("spatial_gym.core.vlm_env")
fake_vlm_env.NOOP = "noop"
sys.modules["spatial_gym.core.vlm_env"] = fake_vlm_env

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod); return mod

load("spatial_gym.core.metrics", CORE / "metrics.py")
fd = load("spatial_gym.core.dynamics.forward_mc.metrics", CORE / "dynamics/forward_mc/metrics.py")

m = fd.ForwardDynamicsMCMetrics()
trajs = [[{"success": True}], [{"success": False}], [{"success": True}]]
info = {"valid": [False, True, True], "action_name": ["x", "y", "y"]}
r = m.compute(trajs, episode_info=info)
assert r.scalars["n_invalid_envs"] == 1
assert r.scalars["success_rate"] == 0.5
assert r.scalars["acc_y"] == 0.5
print("OK")
PY
```

**看哪里**：stdout（pure-Python 单测，无落盘）。
**期望**：`OK`。失败说明 metric 没把 `valid=False` 的 env 从 success_rate / per-action 分子分母里都剔掉。

---

## 10. System prompt 占位符替换 / `<answer>` 注入

跑一轮（任何 agent 都可以；random 最便宜），从 `conversations.jsonl` grep 三个必出现标记。每行 = 一个 env 的完整 conversation，所以 `grep -c` 数 = 命中 env 数。

```bash
python scripts/run_forward_dynamics.py \
    --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless \
    env.num_variations=1 env.num_repeats=1 \
    --save_trajectories --log_dir logs/dbg-prompt
for tag in "Action vocabulary" "Pick exactly one" "<answer>"; do
  echo -n "$tag: "
  grep -c "$tag" logs/dbg-prompt/*/*/run_*/conversations.jsonl
done
```

**看哪里**：上面 `for` 循环 stdout，三行 `tag: <count>`。
**期望**：三个 count 都 ≥ 1。失败定位：
- `Action vocabulary` = 0 → `action_help` 占位符没替换（FD-MC system prompt 没注入 task graph 的 action 词典）
- `Pick exactly one` = 0 → `letters` / `n_choices` 占位符没替换（模型不知道 MC 的字母集合）
- `<answer>` = 0 → `with_answer_tag` / `ANSWER_TAG_INSTRUCTION` 没追加到 system prompt（模型不知道要包 `<answer>` tag，下游 `_parse_letter` 退回纯文本扫描）

---

## 11. action_failed envs 被剔除（FD 行为）

> 用于含"非法动作"概念的 task（PT 越界 el / SR 重复占位 / CR blocked move）。
> 多步路径放大失败概率：每步都让 random sampler 有机会抽到非法 action，`valid=False` 应该集中出现。
> 失败 env 的 obs 仍返回当前渲染图，task 的 `format_observation` 在文本里告知动作失败（这一条 recipe 只验证 FD-MC 的剔除，不验证渲染）。

```bash
# 例：PT — 用 path_length 5 让 el 越界的概率显著提升
python scripts/run_forward_dynamics.py \
    --task SpatialGym-PerspectiveTaking-FD-MC-v0 --agent random --headless \
    --path_length 5 5 --save_trajectories --log_dir logs/dbg-fail \
    env.num_variations=2 env.num_repeats=4
jq '{n_invalid_envs, success_rate}' logs/dbg-fail/*/*/run_*/summary.json
jq -r '"\(.env_idx)\t\(.valid)"' logs/dbg-fail/*/*/run_*/per_env_metrics.jsonl
```

**看哪里**：上面两条 `jq`（首选）。
**期望**：`n_invalid_envs > 0`；`valid=false` 的 env 在 metric 中被剔（`success_rate` 仍是 0–1 浮点数，分母 = `num_envs - n_invalid_envs`）。

**失败定位**：
- `valid` 全 true → task 没暴露 `info["action_failed"]`（PT 应 `is_el & ~valid`、SR 在 `_pre_physics_step` 设置、CR 把 `_move_blocked` 写进 `_step_info`）。
- `n_invalid_envs` 数对但 `success_rate` 异常 → 看 `forward_mc/metrics.py` 是否把 `valid=False` 行从分子分母都剔了（参考 recipe #9）。
