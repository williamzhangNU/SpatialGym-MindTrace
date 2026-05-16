# Inverse Dynamics + Multiple Choice (ID-MC) — Plan

> 兄弟设计：Forward Dynamics + MC（[doc/dynamics/README.md](README.md)）。ID-MC 与 FD-MC 共享 `dynamics/base.py` 与 `dynamics/mc/` 抽象，差异点：distractor 由 state 改为 action path，且必须在 setup 阶段执行验证保证 GT 终态唯一。

## 1. 目标

给定 INITIAL + FINAL 两张图，agent 从 D+1 条候选 action path 中选出能把 INITIAL 推到 FINAL 的那一条。支持 multi-step 路径；正确性由 simulator 真实执行验证（path 名称不要求唯一，但终态必须唯一）。MVP scope：MentalRotation only。

## 2. Architecture

### 2.1 文件布局

```
dynamics/
  base.py                       # zero change
  mc/
    payload.py                  # + InverseMCQuestion；rename MCQuestion → ForwardMCQuestion
    distractors.py              # rename DistractorSampler → StateDistractorSampler
    path_distractors.py         # NEW: PathDistractorSampler + RandomPathDistractorSampler
    __init__.py                 # 对称 re-export
  forward_mc/                   # 仅符号 rename，语义不变
  inverse_mc/                   # NEW: cfg / sim / vlm / metrics / __init__
  __init__.py                   # 对称 re-export
```

### 2.2 命名对称

| FD | ID |
|---|---|
| `ForwardMCQuestion` | `InverseMCQuestion` |
| `StateDistractorSampler` | `PathDistractorSampler` |
| `RandomStateDistractorSampler` | `RandomPathDistractorSampler` |
| `ForwardDynamicsMC{Cfg,Env,Metrics}` | `InverseDynamicsMC{Cfg,Env,Metrics}` |
| `VLMForwardDynamicsMCEnv{,Cfg}` | `VLMInverseDynamicsMCEnv{,Cfg}` |

共享：
- `DistractorSamplerCfg`（`num_distractors / max_resamples` 概念两侧通用，不重复定义）
- `core/utils/letter.py` 的 `parse_letter`（FD/ID 共用 letter 解析）

## 3. Sim flow — `InverseDynamicsMCEnv.reset() → list[InverseMCQuestion]`

> 配置入口：path 长度复用 FD 既有的 `cfg.path_length_range: tuple[int, int]`（CLI `--path_length MIN MAX`，每个 env 取一个 `L_i`）。Phase 2 上限 `MAX_RESAMPLES = 20` 写成 `InverseDynamicsMCEnv` 类常量，**不进 cfg**——失败本就是异常路径，不值得多给用户一个旋钮。

1. `env.reset()`
2. Sample `s_init` per env → `set_states + commit + render` → `initial_imgs`（**render #1**）
3. Sample GT lengths `L_i ∈ path_length_range` + GT paths → 一次 batched rollout（`max(L_i) × env.step`，inactive 用 noop_row 占位）→ `gt_states = task_graph.get_states()`、`final_imgs`（**render #2**）、`gt_valid` mask
4. **Phase 1 fill**（`D × 1` 次 batched rollout）
   - for `d in 0..D-1`：`set_states(s_inits) + commit`；每个 env 抽一条长度 `= L_i` 的随机 path；一次 batched rollout；`end_states = task_graph.get_states()`；标记 `collision_d = (end_states == gt_states) | ever_invalid | duplicate_within_env`
5. **Phase 2 patch**（`≤ MAX_RESAMPLES` 次 batched rollout）
   - while 仍有 pending `(env_i, slot_d)`：再次 `set_states(s_inits) + commit`；只为 pending 槽位抽新 path、其余位置填 noop；一次 batched rollout；更新 collision mask
   - 超过 `MAX_RESAMPLES` 仍未填满 → 这些 env 的 `distractor_valid[i] = False`，进入 §6.R3 的 invalid-env 通道
6. `valid[i] = gt_valid[i] AND distractor_valid[i]`；per-env shuffle `[GT, *distractors]` → `InverseMCQuestion`

### 3.1 Cost model

- **Renders per reset：2**（仅 initial + final，与 D 无关 → 比 FD-MC 的 `D+2` 更便宜）
- **`env.step` per reset**：`max(L_i) + D × max(L_i) × (1 + avg_resamples)`
- **Parallelism**：每次 rollout 都是单次 batched `env.step` 循环，inactive 用 noop 占位；Isaac vector env 在 GPU 上对全 batch 等代价仿真，wall-clock 与剩余活跃数无关
- **长尾**：MR 上 collision 概率 `≈ 1/|reachable(L)|`（量级 < 1/100），retry 平均 < 0.1 次；action 词表小的 task（PT/CR/AC）后续可换 hard-negative `PathDistractorSampler` 缓解

## 4. VLM flow

### 4.1 User turn 模板

```
INITIAL scene:
  <IMAGE>

FINAL scene (after a sequence of actions):
  <IMAGE>

CANDIDATES (which action sequence transforms INITIAL into FINAL?):
  A: yaw +1 → pitch -2
  B: roll -1 → yaw -1
  ...
```

### 4.2 System prompt

占位符 `{letters} / {n_choices} / {action_help}` 与 FD 同；step / 解析 / scoring 直接共用 FD 的 letter parser 与 single-turn 终止逻辑。

## 5. Metrics

`InverseDynamicsMCMetrics` 镜像 `ForwardDynamicsMCMetrics`：
- **Scalars**：`success_rate / avg_reward / n_invalid_envs / acc_<gt_path_name>`
- **Per-env**：`valid / gt_path / correct_letter / picked_letter / parsed_action / raw_text / success / summary`
- `valid=False` envs 在 rate 计算前剔除（见 §6.R3，剔除已上移到 orchestrator）

## 6. Cross-cutting refactors（与 ID 一并落地）

三处与 ID 共生但与具体 form 解耦的整理。先于 ID 实现，否则 ID 会被迫复制 FD 的旧形态。

### R1 — FD 符号对称重命名

| Before | After |
|---|---|
| `MCQuestion` | `ForwardMCQuestion` |
| `DistractorSampler` | `StateDistractorSampler` |
| `RandomDistractorSampler` | `RandomStateDistractorSampler` |
| `MentalRotationNeighborDistractorSampler` | `MentalRotationNeighborStateDistractorSampler` |
| `NeighborDistractorSamplerCfg` | `NeighborStateDistractorSamplerCfg` |

触面：`mc/payload.py`、`mc/distractors.py`、`mc/__init__.py`、`forward_mc/{sim,vlm,__init__}.py`、`dynamics/__init__.py`、`mental_rotation/mental_rotation_graph.py`。

### R2 — 统一 entry script

- 重命名 `scripts/run_forward_dynamics.py → scripts/run_dynamics.py`
- gym `register(...)` kwargs schema：
  - `task_graph_entry_point`（不变）
  - `dyn_cfg_entry_point`（rename from `fd_cfg_entry_point`）
  - `dyn_env_entry_point`（**NEW** — 替代脚本里硬编码的 `ForwardDynamicsMCEnv`）
  - `vlm_cfg_entry_point`（不变）
  - `vlm_env_entry_point`（**NEW** — 替代脚本里硬编码的 `VLMForwardDynamicsMCEnv`）
- 同一脚本通过这 5 个 entry point 解析 FD-MC / ID-MC 任意 form，CLI 不变（`--num_distractors / --path_length / --save_trajectories / --log_dir / --log_image_envs`，Hydra `env.xxx=val` / `agent.xxx=val`）
- 更新 5 个已注册 FD task（MR/PT/AC/CR/SR）的 `__init__.py`

### R3 — Orchestrator 用 `valid` 做 active mask（**全 form / 全 task 通用**）

`core/orchestrator.py:82` 改一行，**复用** line 67 已经取到的 `info` dict（不要再调 `episode_info()`，遵守 gym `(obs, info) = reset()` 标准契约 + 避免 `valid` 在两条路径同源化）：

```python
# line 67: obs, info = self.vlm_env.reset()    ← 已存在
# line 82: 改这一行
active = list(info.get("valid", [True] * num_envs))
```

效果（覆盖所有 form / task）：
| 场景 | 改动前 | 改动后 |
|---|---|---|
| FD invalid env（recipe #11，PT/CR/AC 的 action_failed 提前出现在 GT rollout） | 仍被 `agent.act()` 浪费 API 成本，trajectory 走完才在 metric 阶段剔除 | reset 完即标 inactive，永不入 `agent.act()` |
| ID Phase 2 retry 仍失败的 env | （新功能，本就需要这个机制兜底） | 同上 |
| 任何未来 form / task | 只要 reset 的 info 里塞 `valid` key 就免费获益 | — |

- Invalid env 的 `trajectories[i] = []`，metrics 既有的 `if traj` 守卫（FD `metrics.py:50-66`）已正确处理（per-env row 写 `valid=False` + 空字段）
- 向后兼容：无 `valid` key 时 fallback 全 active
- 长期可考虑：metrics 的 `valid` 过滤也下沉到这一处统一；当前先共存（同源 `q.valid`，零 drift 风险）

## 7. MR 接入

`mental_rotation/__init__.py` 仅新增一条 register（MR env / graph / state node 全部零改动）：

```python
gym.register(
    id="SpatialGym-MentalRotation-ID-MC-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point":   f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "task_graph_entry_point": f"{__name__}.mental_rotation_graph:MentalRotationGraph",
        "dyn_cfg_entry_point":   "spatial_gym.core.dynamics:InverseDynamicsMCCfg",
        "dyn_env_entry_point":   "spatial_gym.core.dynamics:InverseDynamicsMCEnv",
        "vlm_cfg_entry_point":   "spatial_gym.core.dynamics:VLMInverseDynamicsMCEnvCfg",
        "vlm_env_entry_point":   "spatial_gym.core.dynamics:VLMInverseDynamicsMCEnv",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point":   "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
```

`MentalRotationGraph.sample_state / sample_action`、`RotationState.__eq__`（hemisphere canonicalization + 4dp rounding，hash-stable）开箱即用。

## 8. Future TODOs（不在 MVP）

### 8.1 ID-MC 横向扩展到其它 task

| Task | Register | 备注 |
|---|---|---|
| `SpatialGym-PerspectiveTaking-ID-MC-v0` | `perspective_taking/__init__.py` 加一条 | action 词表小（az/el ± step），随机 distractor 容易撞 GT 终态 → 优先用 hard-negative `PathDistractorSampler`；`el` 边界外的 path 走 GT retry 兜底 |
| `SpatialGym-ActiveClosure-ID-MC-v0` | `active_closure/__init__.py` 加一条 | 同上 |
| `SpatialGym-CameraRelocalization-ID-MC-v0` | `camera_relocalization/__init__.py` 加一条 | `move_forward` 撞墙会 action_failed，GT retry 直接派上用场；hard-negative 可复用 FOV-IoU 邻域 |
| `SpatialGym-SpatialRelation-ID-MC-v0` | `spatial_relation/__init__.py` 加一条 | SR 是 single-step terminal task，path_length=(1,1) 即可 |

每个 task 接入只需在 `__init__.py` 加一条 register（参考 §7 MR 的格式），env / graph 完全零改动。

### 8.2 其它增强

- Hard-negative `PathDistractorSampler`（perturb-GT-edge 策略；按需 opt-in）
- `acc_len_<L>` length-bucketed accuracy（FD/ID 共享改进，替代稀疏的 `acc_<full_path_name>`）
- `inverse_freeform`：agent 直接生成 path 字符串，复用 sim 层 GT rollout，VLM 层换 free-form parser
- 已实现但未在 Plan 中明文的 cross-form 改进:
  - `dynamics/mc/base_sim.py` + `base_metrics.py` + `base_vlm.py` 三层 base，FD / ID 都是薄壳
  - GT rollout 也走 `_sample_and_rollout_with_retry`（不止 distractor 才 retry），抵消失败 action 的损耗

## 9. 实施 Checklist

按依赖顺序，每步独立可验证。

### Step 1 — Cross-cutting refactors（必须最先）

- [x] **R1**：重命名 FD 符号（见 §6.R1 触面表）
- [x] **R2**：rename `run_forward_dynamics.py → run_dynamics.py`；脚本读 `dyn_cfg/dyn_env/vlm_cfg/vlm_env` 4 个 entry point；更新 MR/PT/AC/CR/SR 的 5 条 register
- [x] **R3**：`core/orchestrator.py:82` 用 line 67 的 `info.get("valid", ...)` 初始化 `active`；确认 `metrics.compute` 与 `trajectory_logging.save_run` 在 `trajectories[i]=[]` 下不崩；跑一次 PT/CR/AC 的 FD recipe #11 验证 invalid env 不再走 `agent.act()`
- [ ] FD recipes #1 / #3 / #10（MR）全绿 → 无功能回归  ← *需要 Isaac Lab 运行时验证*

### Step 2 — Shared letter parser

- [x] 抽 `_LETTER_RE + _parse_letter` 到 `dynamics/mc/letter.py`，导出 `parse_letter`（最终落在 `dynamics/mc/` 而非 `core/utils/`，因为只有 MC VLM 层用，应该和 payload / distractors 同居）
- [x] FD `forward_mc/vlm.py` 改为 import

### Step 3 — Path distractor 框架

- [x] `mc/payload.py` 加 `InverseMCQuestion`（`initial_image / final_image / candidate_paths / candidate_end_states / correct_index / valid`）
- [x] `mc/path_distractors.py`（NEW）：`PathDistractorSampler` ABC + `RandomPathDistractorSampler`（按 `tuple(e.name for e in path)` 在 env 内 dedup）
- [x] 更新 `mc/__init__.py` + `dynamics/__init__.py` 导出

### Step 4 — ID-MC 实现

- [x] `inverse_mc/cfg.py`：`InverseDynamicsMCCfg`（`sampler_cfg / sampler_cls=RandomPathDistractorSampler / path_length_range / task_settings`，**不含 `max_resamples`**）+ `VLMInverseDynamicsMCEnvCfg`（system prompt template）
- [x] `inverse_mc/sim.py`：`InverseDynamicsMCEnv`（单循环 sample-and-fill，最多 `D + MAX_RESAMPLES` 轮，类常量 `MAX_RESAMPLES = 20`，§3.4 / §3.5 的 Phase 1+2 合并为一个循环 —— 同样的总采样预算，但代码量减半）；reset 返回的 `info` 暴露 `valid`；`episode_info` 暴露 `correct_index / gt_path_name / num_choices / valid`
- [x] `inverse_mc/vlm.py`：`VLMInverseDynamicsMCEnv`（共用 `parse_letter`）
- [x] `inverse_mc/metrics.py`：`InverseDynamicsMCMetrics`
- [x] `inverse_mc/__init__.py` + 更新 `dynamics/__init__.py` 导出

### Step 5 — MR 接入 + 验证

- [x] `mental_rotation/__init__.py` 加 `SpatialGym-MentalRotation-ID-MC-v0` register
- [ ] ID recipes 全绿：
  - **smoke**：`avg_reward / success_rate` 合法浮点、`n_invalid_envs == 0`
  - **random hit rate**：D ∈ {1,3,5} → `success_rate ≈ 1/(D+1)` (±0.10 @ K·B=32)
  - **multi-step**：`per_env_metrics.jsonl` 中每条 `gt_path` 恰含 `L−1` 个 `→`
  - **prompt grep**：`conversations.jsonl` 中 `"Inverse"` / `"Pick exactly one"` / `"<answer>"` 各 `≥1` 次
  - **distractor retry tail**：抽样 `episode_info` 看 retry 次数分布是否符合 §3.1 预期

### Step 6 — Docs

- [ ] `doc/dynamics/README.md`：加 ID-MC 板块 + 状态表
- [ ] `doc/dynamics/debugging-recipes.md`：ID 版 recipe #1 / #2 / #3 / #10 + 新增 distractor retry tail monitor
- [x] 顶层 `README.md`：ID-MC 简介与 FD-MC 并列 + 更新 `run_dynamics.py` CLI + 更新 dynamics 表(增加 `mc/` 行,标注 base shells)
