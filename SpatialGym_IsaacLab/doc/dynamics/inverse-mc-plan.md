# Inverse Dynamics + Multiple Choice (ID-MC)

> 实现已落地于 `source/spatial_gym_core/spatial_gym/core/dynamics/inverse_mc/`，与 FD-MC 共享 `dynamics/mc/` base 层。
> 行为细节读代码；本文档保留**为什么这样设计**与**还没做完的事**。
> 调试 / 验证：[debugging-recipes.md](debugging-recipes.md) (FD-MC + ID-MC 通用)。

## 1. 设计要点（代码不直说的部分）

### 1.1 与 FD 的命名对称

| FD | ID |
|---|---|
| `ForwardMCQuestion` | `InverseMCQuestion` |
| `StateDistractorSampler` | `PathDistractorSampler` |
| `RandomStateDistractorSampler` | `RandomPathDistractorSampler` |
| `ForwardDynamicsMC{Cfg,Env,Metrics}` | `InverseDynamicsMC{Cfg,Env,Metrics}` |
| `VLMForwardDynamicsMCEnv{,Cfg}` | `VLMInverseDynamicsMCEnv{,Cfg}` |

共享：`mc/{base_sim,base_metrics,base_vlm}.py` 三层 base（FD/ID 都是薄壳）、`mc/payload.py` 双 question dataclass、`mc/letter.py` 的 `parse_letter`、`mc/distractor_cfg.py` 的 `DistractorSamplerCfg`。`PathDistractorSampler` ABC 落在 `inverse_mc/distractors.py`，与 `forward_mc/distractors.py` 的 `StateDistractorSampler` 各归各家、形态对称。

### 1.2 Cost model

- **Renders / reset：固定 2 次**（initial + GT final），与 D 无关 → 比 FD-MC 的 `D+2` 便宜
- **`env.step` / reset**：`L + (1 + retry_factor) × D × L`，L = GT path 长度
- **类常量 `MAX_RESAMPLES = 20`**（写在 `InverseDynamicsMCEnv` 内，不进 cfg —— 分布失败本就是异常路径）
- **Phase 1/2 合并实现**：reuse FD 已有的 `_sample_and_rollout_with_retry`（`base_sim.py`），GT 与 distractor 都走它；GT 是 n_slots=1 特例 + 无 accept_fn，distractor 是 n_slots=D + accept_fn 拒掉撞 GT 终态 / env 内重名

### 1.3 长尾

| Task | 撞 GT 终态概率 | 兜底 |
|---|---|---|
| MR | `≈ 1/|reachable(L)|`，量级 < 1/100 | random sampler 足够 |
| PT / CR / AC | action 词表小，概率高 | 未来 hard-negative `PathDistractorSampler`；当前靠 retry 兜底 |

### 1.4 Orchestrator 通用 valid mask

`core/orchestrator.py:82` 已改用 `reset()` info 里的 `valid` 初始化 active mask（FD/ID 共用）：reset 失败的 env 在 `agent.act()` 前就被剔，不浪费 API 成本。任何未来 form 的 reset 只要在 info 里塞 `valid` key 就免费获益。

## 2. MR 接入示例

`mental_rotation/__init__.py` 一条 register（env / graph / state node 零改动）。其它 task 接入照搬此模板，只换 task 名字：

```python
gym.register(
    id="SpatialGym-MentalRotation-ID-MC-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point":     f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "task_graph_entry_point":  f"{__name__}.mental_rotation_graph:MentalRotationGraph",
        "dyn_cfg_entry_point":     "spatial_gym.core.dynamics:InverseDynamicsMCCfg",
        "dyn_env_entry_point":     "spatial_gym.core.dynamics:InverseDynamicsMCEnv",
        "vlm_cfg_entry_point":     "spatial_gym.core.dynamics:VLMInverseDynamicsMCEnvCfg",
        "vlm_env_entry_point":     "spatial_gym.core.dynamics:VLMInverseDynamicsMCEnv",
        "random_cfg_entry_point":  "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point":     "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
```

## 3. 下一步（按依赖顺序）

> §3.1 是当前 plan 主线（dynamics 作者本人推进）；§3.2 等 §3.1 全绿后才分发到 task owner，所以在 [../assignments.md](../assignments.md) 里 §3.2 的子项都先挂在每人的 "Deferred" 段。

### 3.1 MR 运行时验证（current focus）

照 [debugging-recipes.md](debugging-recipes.md) 跑 ID 标签的 recipes：

- [ ] recipe #1 (smoke)：`avg_reward / success_rate` 合法浮点、`n_invalid_envs == 0`
- [ ] recipe #2 (random hit rate)：D ∈ {1,3,5} → `success_rate ≈ 1/(D+1)` (±0.10 @ K·B=32)
- [ ] recipe #3 (multi-step)：`per_env_metrics.jsonl` 中每条 `gt_path` 恰含 `L−1` 个 `→`
- [ ] recipe #7 (prompt grep)：`Inverse` / `Pick exactly one` / `<answer>` 各 ≥1 次
- [ ] recipe #10 (retry tail)：MR 高 D / 多步下 `n_invalid_envs == 0`

### 3.2 横向接入其它 task（validation gated by §3.1）

每 task 接入分两步，**只有第二步被 §3.1 gating**：

1. **register**（不 gated，可与 FD register 一起加）：`__init__.py` 加一条 ID-MC register（参考 §2 模板，4-5 行 kwargs，env / graph 零改动）
2. **validation**（等 §3.1 全绿后启动）：跑 [debugging-recipes.md](debugging-recipes.md) Tier A (#1/#3/#7) + ID-only #10

下表 owner 列对应 [../assignments.md](../assignments.md) Deferred 子段。

| Task | Owner | gym id (待注册) | 备注 |
|---|---|---|---|
| PerspectiveTaking | @zhuangzhe | `SpatialGym-PerspectiveTaking-ID-MC-v0` | action 词表小，撞 GT 概率高 → 可选 hard-negative；`el` 越界靠 GT retry 兜底 |
| ActiveClosure | @pingyue | `SpatialGym-ActiveClosure-ID-MC-v0` | 同上 |
| CameraRelocalization | @jingwen | `SpatialGym-CameraRelocalization-ID-MC-v0` | `move_forward` 撞墙触发 retry 兜底；hard-negative 可复用 FOV-IoU 邻域 |
| SpatialRelation | @zhuangzhe | `SpatialGym-SpatialRelation-ID-MC-v0` | single-step terminal，`path_length=(1,1)` 即可 |

### 3.3 Docs

- [ ] `doc/dynamics/README.md`：加 ID-MC 板块 + 状态表（标题改 "Dynamics 模块 (FD-MC + ID-MC)"，§4 删掉 "inverse_mc 未来扩展"）
- [x] `doc/dynamics/debugging-recipes.md`：FD/ID 合并版
- [x] 顶层 `README.md`：ID-MC 简介与 FD-MC 并列

## 4. 未来增强（非 MVP）

- Hard-negative `PathDistractorSampler`（perturb-GT-edge 策略；按需 opt-in，PT/AC/CR 受益最大）
- `acc_len_<L>` length-bucketed accuracy（FD/ID 共享改进，替代稀疏的 `acc_<full_path_name>`）
- `inverse_freeform`：agent 直接生成 path 字符串，复用 sim 层 GT rollout，VLM 层换 free-form parser
- per-env retry 计数外露到 `episode_info`，让 recipe #10 能直接看分布而不是只看 invalid 兜底

> 跨 FD/ID 的方向（prefix-shared distractor、action 分类采样等）汇总在
> [`future-enhancements.md`](future-enhancements.md)。
