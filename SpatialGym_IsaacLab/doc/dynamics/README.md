# Dynamics 模块 (FD-MC + ID-MC)

> 设计 / 用法：[SpatialGym README — Forward Dynamics + Multiple Choice](../../../README.md#forward-dynamics--multiple-choice-fd-mc)。
> 调试 / 验证：[debugging-recipes.md](debugging-recipes.md)（FD + ID 通用）。
> 未来增强：[future-enhancements.md](future-enhancements.md)。
> State API 现状：MR / PT / SR / AC / CR 已迁移；NovelPathDiscovery 等 env 主体写完后再一次到位。详见 [`../state-api-refactor.md`](../state-api-refactor.md)。

## 1. 设计要点（代码不直说的部分）

### 1.1 FD ↔ ID 命名对称

| FD | ID |
|---|---|
| `ForwardMCQuestion` | `InverseMCQuestion` |
| `StateDistractorSampler` | `PathDistractorSampler` |
| `RandomStateDistractorSampler` | `RandomPathDistractorSampler` |
| `ForwardDynamicsMC{Cfg,Env,Metrics}` | `InverseDynamicsMC{Cfg,Env,Metrics}` |
| `VLMForwardDynamicsMCEnv{,Cfg}` | `VLMInverseDynamicsMCEnv{,Cfg}` |

共享：`mc/{base_sim,base_metrics,base_vlm}.py` 三层 base + `mc/payload.py` 双 question dataclass + `mc/letter.py` 的 `parse_letter` + `mc/distractor_cfg.py` 的 `DistractorSamplerCfg`。`PathDistractorSampler` ABC 落在 `inverse_mc/distractors.py`，与 `forward_mc/distractors.py` 的 `StateDistractorSampler` 各归各家、形态对称。

### 1.2 Cost model

| | Renders / reset | env.step / reset |
|---|---|---|
| FD-MC | `D + 2` | `L` |
| ID-MC | **固定 2**（initial + GT final，与 D 无关） | `L + (1 + retry_factor) × D × L` |

- ID `MAX_RESAMPLES = 20`（类常量，写在 `InverseDynamicsMCEnv` 内，不进 cfg —— 分布失败本就是异常路径）
- ID Phase 1/2 合并：reuse FD 已有的 `_sample_and_rollout_with_retry`（`base_sim.py`），GT 与 distractor 都走它。GT 是 n_slots=1 + 无 accept_fn，distractor 是 n_slots=D + accept_fn 拒掉撞 GT 终态 / env 内重名。

### 1.3 长尾

| Task | 撞 GT 终态概率 | 兜底 |
|---|---|---|
| MR | `≈ 1/|reachable(L)|`，量级 < 1/100 | random sampler 足够 |
| PT / CR / AC | action 词表小，概率高 | 未来 hard-negative `PathDistractorSampler`；当前靠 retry 兜底 |

### 1.4 Orchestrator 通用 valid mask

`core/orchestrator.py:82` 用 `reset()` info 里的 `valid` 初始化 active mask（FD/ID 共用）：reset 失败的 env 在 `agent.act()` 前就被剔，不浪费 API 成本。任何未来 form 的 reset 只要在 info 里塞 `valid` key 就免费获益。

## 2. 接入新 task

每个 task 加 FD / ID 各一条 register（env / graph / state node 零改动）。MR 的模板：

```python
gym.register(
    id="SpatialGym-MentalRotation-ID-MC-v0",   # 或 -FD-MC-v0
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

task graph + env 侧要做的：

1. **`action_help`**：在 task graph 上设（参考 MR 的 `ACTION_HELP_TEMPLATE`，与 env 共享同一个常量）
2. **`parse_action`**：优先用 `core/utils/answer_tag.extract_answer_tag` 解析 `<answer>` tag，失败回落 task-specific regex（base 已自动注入 `<answer>` 说明）
3. **`sample_action`**：默认继承 `BaseTaskGraph`（委派给 `vlm_env.sample_random_action_with_tensor`），subclass 只需 `super().__init__(env)`。约定：
   - `sample_random_action` 不返回 `done` / terminator（episode 结束交给 `max_episode_steps`）
   - random 分布不要依赖 mid-episode 状态。若 reset 时 invariant（descriptions、num_targets）OK；若像 AC 的 reveal 会改 visibility，就 override `sample_action`
4. **`action_failed`**：含"非法动作"概念的 task 必须暴露（见 §4）

## 3. 状态表

| Task | FD-MC | ID-MC | 备注 |
|---|---|---|---|
| MentalRotation | ✅ ready | ⏳ 验证中（见 §5） | rotations 全合法，无 `action_failed` |
| PerspectiveTaking | ✅ ready | ☐ register 待加 | `(az_idx, el_idx)`；越界 el → `action_failed`；hard-negative 可选 |
| ActiveClosure | ✅ ready | ☐ register 待加 | `(view, reveal_count)`；reveal 越界 → `action_failed`；FD 只 sample `reveal` |
| CameraRelocalization | ✅ ready | ☐ register 待加 | `(pos_ix, pos_iy, yaw_idx)`；blocked move → `action_failed`；hard-negative 可复用 FOV-IoU 邻域 |
| SpatialRelation | ⏳ env 重写 | — gated by env | 词表待定；见 [../pending-tasks.md §1](../pending-tasks.md#1-spatialrelation--env-重写-zhuangzhe) |
| NovelPathDiscovery | ⏳ env 未实现 | — | 见 [../pending-tasks.md §2](../pending-tasks.md#2-novelpathdiscovery--实现-jingwen) |
| MentalFolding | ⏳ design 待写 | — | 见 [../pending-tasks.md §3](../pending-tasks.md#3-mental-folding--新-task-zhuangzhe) |

每 task ID-MC 接入 owner 见 [../assignments.md](../assignments.md) 的 "Deferred" 段。

## 4. action_failed 约定（含"非法动作"概念的 task 必做）

> MR 不需要（rotation 总合法）；其他 task 一旦有"不可达 / 物理冲突"就必须暴露，否则 FD/ID 会把失败也算成功。

- [x] **`info["action_failed"]: Tensor[bool]` per env**：`_pre_physics_step` 通过 `self._step_info["action_failed"]` 暴露上一步是否无效；状态不推进；不 `terminated` 也不 `truncated`。FD `_rollout_random_paths` 把它 OR 进 `ever_invalid` → `valid=False` → metric 剔除。
- 已暴露：PT / SR / CR / AC。
- 失败时 obs 仍渲染当前帧，task 的 `format_observation` 在文本里告知（PT/CR/AC 用前缀，SR 用 `_feedback`）。

## 5. MR FD+ID 验证（current focus）

> 命令在 [debugging-recipes.md](debugging-recipes.md)，此处只跟踪进度。
> 验收：**Tier A 全绿 = 该 form 验收完成**；A 全绿后解锁其他 task 的 ID-MC validation（§6 步骤 3）。

### Tier A 必跑

- [x] [#1 端到端 smoke](debugging-recipes.md#1-fdid-端到端-smoke) — FD+ID
- [x] [#3 多步 path `→` 拼接](debugging-recipes.md#3-fdid-多步-path拼接) — FD+ID
- [x] [#7 system prompt grep](debugging-recipes.md#7-fdid-system-prompt-grep) — FD+ID

### Tier B 统计 / 性能

- [x] [#2 随机命中率 ≈ 1/(D+1)](debugging-recipes.md#2-fdid-随机命中率--1d1) — FD+ID
- [x] [#4 多步不增渲染](debugging-recipes.md#4-fd-可选-多步不增渲染性能回归) — FD only
- [x] [#5 seed 复现 + K×B replay](debugging-recipes.md#5-fdid-同-seed-复现--kb-replay) — FD+ID

### Tier C / D / E（剩余）

- [ ] [#6 超长 path → invalid 剔除](debugging-recipes.md#6-fd-超长-path--invalid-envs-剔除) — PT FD（MR rotations 全合法，触发不了 invalid）
- [x] [#9 pure-python letter + metrics](debugging-recipes.md#9-fdid-pure-python-letter-parse--metrics-剔-invalid无需-isaac-lab) — offline，无需 Isaac Lab
- [ ] [#10 distractor retry tail](debugging-recipes.md#10-id-可选-distractor-retry-tail-健康检查) — MR ID

## 6. 下一步（按依赖顺序）

1. **完成 MR FD+ID 验证**（§5 剩余 #6 / #9 / #10）
2. **其他 task ID-MC register**（不 gated）：参考 §2 模板，env / graph 零改动。owner 表在 [../assignments.md](../assignments.md) Deferred 段
3. **其他 task ID-MC validation**（gated by 步骤 1）：跑 [debugging-recipes.md](debugging-recipes.md) Tier A (#1 / #3 / #7) + ID-only #10
4. **示例**：跑通后按 [../visualizations.md](../visualizations.md) 在 `doc/visualizations/{fd,id}-<task>/` 放示例

> `inverse_mc.py` / `forward_freeform.py` 等扩展方向见 [future-enhancements.md](future-enhancements.md)。
