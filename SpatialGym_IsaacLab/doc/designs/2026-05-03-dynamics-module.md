# Dynamics 评估模块 — 设计文档

**日期**：2026-05-03
**状态**：Phase 1-3 shipped；Phase 4-5 deferred
**作者**：py

## 目标

在已有 SpatialGym task 之上叠加 **dynamics 评估模块**，测试 VLM 对 state
transition 的理解。首版 = **Forward Dynamics + Multiple-Choice (FD-MC)**：给定
初始场景 + 动作，让 VLM 从多张候选图中选出动作执行后的正确场景。

**核心抽象**：state = node，action = edge。所有原语围绕 `(state, action)` 图
展开（`StateNode` / `ActionEdge` / `BaseTaskGraph`）。任何"在图上查询"的新
形式（inverse / free-form / multi-step）都能基于同一套类型扩展，task 端零改动。

## Non-goals

- 不修改任何已有 task env 文件
- 不引入 Manager workflow
- 不动 GRPO / 训练循环

## 总体架构

| 关注点 | 决策 |
|---|---|
| Wrapper 形态 | **组合（不继承）**：`ForwardDynamicsMCEnv(env, task_graph)` + `VLMForwardDynamicsMCEnv(dyn_env, cfg)`。继承会让大量父类逻辑变成形式主义 override |
| Task 接入 | 每 task **新增 1 个文件** `{task}_graph.py`：`StateNode` 子类 + `{Task}Graph(BaseTaskGraph)` 子类。env / env_cfg 不动 |
| 类型契约 | ABC + `@abstractmethod`：`BaseTaskGraph` 给 task 端（5 个方法）、`BaseDynamicsEnv` 给 sim 层 wrapper（4 个方法）。子类显式继承 |
| State / Action | State = task 自定义 frozen dataclass（hashable）。Action = `ActionEdge(name, tensor)`，tensor 长度任意 → 多 DOF action 直接支持 |
| Distractor 采样 | 可插拔 `DistractorSampler` 基类。默认 `RandomDistractorSampler`；MR 已 ship hard-negative `MentalRotationNeighborDistractorSampler` |
| 渲染批量化 | 按候选槽位外循环：set_state → commit_to_sim → sync_and_render 一次。**总共 D + 2 次 render**（1 initial + 1 GT + D distractors，D = num_distractors，与 K×B 的 K 严格区分） |
| VLM 形式 | 单字母 A/B/C/D（**MC = multiple-choice**），复用 `MultiTurnOrchestrator(max_turns=1)` |
| Gym ID | 每 task 每 mode 单独：`SpatialGym-{Task}-FD-MC-v0`（form 后缀显式预留扩展空间） |
| Cfg 边界 | `ForwardDynamicsMCCfg / VLMForwardDynamicsMCEnvCfg` 与 EnvCfg / VLMEnvCfg / AgentCfg / OrchestratorCfg **严格独立，从不嵌套** |

## 类映射表（FD-MC ↔ 原 SpatialGym）

| 新类 | 对应/类比原类 | 关系 | 备注 |
|---|---|---|---|
| `BaseDynamicsEnv` (ABC) | （新增） | 占位符基类 | sim 层契约；FD-MC / future inverse / free-form 都继承 |
| `ForwardDynamicsMCEnv(BaseDynamicsEnv)` | `BaseSpatialEnv` | 组合 | `reset() → list[MCQuery]`；proxy orchestrator 接口 |
| `VLMForwardDynamicsMCEnv` | `BaseVLMEnv` | 同接口异实 | 单 turn MCQ，不继承 BaseVLMEnv |
| `ForwardDynamicsMCCfg` / `VLMForwardDynamicsMCEnvCfg` | `EnvCfg` / `VLMEnvCfg` | 独立 dataclass | 不嵌套 |
| `ForwardDynamicsMCMetrics` | `BaseTaskMetrics` | 继承 | 加 per-action accuracy |
| `BaseTaskGraph` (ABC) | （新增） | 5 抽象方法 | task 自定义图适配器 |
| `MCQuery` | （新增） | dataclass | initial + candidates + correct_index |
| `MentalRotationGraph` / `MentalRotationNeighborDistractorSampler` | （新增） | `BaseTaskGraph` / `DistractorSampler` 子类 | MR 端两个 opt-in 类 |
| `SpatialGym-MentalRotation-FD-MC-v0` | `SpatialGym-MentalRotation-v0` | 并列 gym ID | 同 env class，原 ID 不动 |

## 文件布局

```
source/spatial_gym_core/spatial_gym/core/
  dynamics/
    __init__.py        # re-exports
    base.py            # types + BaseTaskGraph + BaseDynamicsEnv + DistractorSampler*
    forward_mc.py      # ForwardDynamicsMCEnv(+Cfg+Metrics) + VLMForwardDynamicsMCEnv(+Cfg)
    # future:  inverse_mc.py, forward_freeform.py, ...

source/spatial_gym_figural/spatial_gym/figural/mental_rotation/
  mental_rotation_graph.py    # RotationState + MentalRotationGraph + NeighborDistractorSampler
  __init__.py                 # gym.register `SpatialGym-MentalRotation-FD-MC-v0`
  # mental_rotation_env.py / *_env_cfg.py 完全不动

scripts/
  run_forward_dynamics.py     # 入口脚本
```

新 task opt-in 成本：写一个 `{task}_graph.py` 继承 `BaseTaskGraph` + 在
`__init__.py` 加一次 `gym.register`（含 `task_graph_entry_point` /
`fd_cfg_entry_point` / `vlm_cfg_entry_point` kwargs）。env / env_cfg 不动；
core 不动。

## 数据流

```
{Task}Env (existing) ←─── reads/writes private buffers ───┐
        │                                                  │
        ▼                                                  │
{Task}Graph(BaseTaskGraph)  ────────────────────────────────┘
        │  get/set_state, commit_to_sim, edges, sample_state
        ▼
ForwardDynamicsMCEnv(BaseDynamicsEnv)
        │  reset() → D+2 batched renders → list[MCQuery]
        ▼
VLMForwardDynamicsMCEnv
        │  reset/step over MCQuery (single-turn MCQ)
        ▼
MultiTurnOrchestrator(max_turns=1)
```

**渲染批量化**：按候选槽位外循环 — 每槽位为所有 N 个 env 一次性 set_state +
commit_to_sim + sync_and_render，共 D+2 次 render（1 initial + 1 GT + D
distractors），比 per-env 串行 N×(D+2) 快 N 倍。

## 实现 Checklist（追踪进度）

> 进度规则：完成项 `[x]`；未完成 `[ ]`；偏差用 `(note: ...)` 追加。

### Phase 1-3 (shipped)

- [x] **Phase 1 core 子包** —— `base.py`（原语 + 2 个 ABC + sampler）+ `forward_mc.py`（FD-MC 全套：cfg / sim env / vlm env / metrics）+ `__init__.py` 导出
- [x] **Phase 2 MentalRotation 接入** —— `mental_rotation_graph.py`（`RotationState` + `MentalRotationGraph` + `MentalRotationNeighborDistractorSampler`）+ `gym.register SpatialGym-MentalRotation-FD-MC-v0`
- [x] **Phase 3 入口与文档** —— `scripts/run_forward_dynamics.py` + README + 本设计文档
- [ ] **Phase 3 端到端 smoke test** —— `python scripts/run_forward_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless`（需 Isaac Lab 环境；syntax 已校验）

### Phase 4 (deferred) — `BaseSpatialEnv` state-interface 标准化

> 触发条件：≥3 个 task opt-in FD。目的：降低 task graph 子类访问 env 私有缓冲的耦合。

- [ ] 把 `get_state / set_state / commit_to_sim` 提到 `BaseSpatialEnv`（或 `StatefulEnvMixin` opt-in mixin）
- [ ] 同步把 MR env 的 `_current_quat / _write_poses` 改 public（`current_state / commit_poses`）

### Phase 5 (deferred) — 多步 action 支持

> 单 turn MCQ 不变，但 init→goal 之间是 ≥2 步 `ActionEdge` 序列。

**设计**：新增 `ActionPath(edges: tuple[ActionEdge, ...])` frozen dataclass，
`name` property 自动 join 子 edge name。**不**改动 `ActionEdge` 自身（保持
"一条图边 = 一次 env.step" 语义）。`ForwardDynamicsMCCfg` 加 `path_length: int = 1`
（向后兼容）。`_apply_actions` 外层 for loop 按 path index batched step。

- [ ] `core/dynamics/base.py`：`ActionPath` 新类型
- [ ] `core/dynamics/forward_mc.py`：`path_length` cfg + `_sample_episode` 返回 `list[ActionPath]` + `_apply_actions` 多步循环
- [ ] `MCQuery.action`：`ActionEdge → ActionPath`

### Phase 5b (deferred) — state-conditional action validity

> 多步场景下中间 state 可能不 support 所有 edges（如已 done 不能 rotate）。
MR 是 state-independent 不需要；通用 task（导航 / pick-place）需要。

- [ ] `BaseTaskGraph` 加默认实现 `supported_edges(state) -> list[ActionEdge]`，默认返回 `self.edges()`（兼容现有 task）
- [ ] `_sample_episode`（path_length > 1 时）从 `supported_edges(current_state)` 选 edge

### Phase 5c (deferred, 可选) — State / Edge metadata 扩展

> 当前 `StateNode = Hashable` + 单一 `ActionEdge` 已足够。两个可选方向：

- [ ] `BaseState` 标记类 / per-task `ActionEdge` 子类化 —— 评估为 **YAGNI，不打算做**
- [ ] `ActionEdge` 加可选 `meta: dict` 字段（仅当 metric 分析强烈需要时引入；trade-off：`Any` 类型）

## 核心设计决策（已确定）

| 问题 | 决策 |
|---|---|
| State payload | task 自定义 frozen dataclass，绝对世界系（与现有 `_current_quat` 一致） |
| Distractor 默认 | `RandomDistractorSampler` —— hash 去重 + `max_resamples` 重采，超出报错 |
| Distractor 相机 | 强制复用 GT 相机/光照（统一走 `_sync_and_render()`） |
| Action 选择 | `task_graph.edges()` 排除 noop / done / 多步终止类 |
| Action arity | `tuple[float, ...]` 长度任意；多 DOF 已支持，多步序列见 Phase 5 |
| Wrapper 是否继承 base | **否**（组合更 modular） |
| 类型契约形式 | ABC + `@abstractmethod`（去掉 Protocol / runtime_checkable） |
| Letters | `string.ascii_uppercase`（A-Z），按 `num_distractors + 1` 切片 |
| Orchestrator | 复用 `MultiTurnOrchestrator(max_turns=1)`，不写新 orchestrator |
