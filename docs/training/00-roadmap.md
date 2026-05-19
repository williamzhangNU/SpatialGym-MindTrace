# Roadmap

> Phase-level 长期 track（living）。Phase 0 sprint detail 在 [01-phase0-checklist.md](01-phase0-checklist.md)。
> 状态标记：`[ ]` 未开始 · `[~]` 进行中 · `[x]` 完成。每个 phase 完成后回来 review。

## Phase 概览

每个 phase 由其主导的"环境切换 primitive"区分；primitive 决定了进程模型和任务支持的形态。

| Phase | 进程数 | 关键 primitive | 任务形态 | 主要工作 |
|---|---|---|---|---|
| **0 — MVP** | 1 | `env.reset()`（variation 级 partial reset） | 单 task | 跑通 verl + GRPO，第一条 curve |
| **1 — Reward & quality** | 1 | `env.reset()`（同上） | 单 task | reward registry + train shaping + sglang benchmark |
| **2 — Multi-task curriculum** | 1 | **`env.close()` + `gym.make(<新 task>)`** | 多 task（顺序，每 N grad step 切） | curriculum scheduler |
| **3 — Multi-process** | N | **`@ray.remote` IsaacEnvActor** | 多 task（并发） | Ray actor 包 `SpatialGymVecEnv` |

每个 phase 是上一阶段的纯加法升级 — primitive 换了，前一阶段的代码不动。

## Phase 0 — MVP · primitive: `env.reset()`

目标：verl + Mental Rotation GRPO 跑通，第一条 reward 上升 curve。
Sprint detail → [01-phase0-checklist.md](01-phase0-checklist.md)。

- [~] 代码侧完成（gym_adapter / reward / rollout_collector / verl_runner stub / configs +
  protocol 契约层 + 22/22 tests）。下一步：install + verl 集成 + dry run + 100-step curve
  （详见 [01-phase0-checklist.md](01-phase0-checklist.md) §下一步）
- [ ] Phase 0 全部完成 → MVP 1.0

## Phase 1 — Reward & Training quality · primitive: `env.reset()`

### 1.1 实现每 task 的 env-side reward registry

现状：所有 task 用 `return torch.zeros(self.num_envs, device=self.device)` 占位。
设计哲学（两层 switch / scalable / modular）→ 见 [02-directory-structure.md](02-directory-structure.md) §3 `reward.py`。

**先做（cross-task 一次性）**：在每个 task 的 `*EnvCfg` 上加 `reward_name: str = "sparse"`，
`_get_rewards` 按它 dispatch 到 registry。否则 Phase 0 的
[grpo_base.yaml](../../SpatialGym_RLTraining/configs/_base/grpo_base.yaml)
里的 `env.cfg_overrides.reward_name` 是 silent no-op（setattr 写上但 env 不读）。

每 task 至少注册：
- `"sparse"`（success → 1, else 0）作为兜底
- 一个 task-natural shaping（按 task 语义命名，如 `neg_angle` / `pose_distance` / `coverage`）

- [ ] `MentalRotation` — `sparse` + 基于 goal quat 夹角的 shaping
- [ ] `ActiveClosure` — `sparse` 兜底（perception 任务无 natural distance；可选 `reveal_progress`）
- [ ] `PerspectiveTaking` — `sparse` + (az, el) grid distance
- [ ] `SpatialRelation` — `sparse` + constraints 满足比例
- [ ] `CameraRelocalization` — `sparse` + pose distance
- [ ] `NovelPathDiscovery` — `sparse` + coverage（exploration 任务）

### 1.2 实现 `train/reward.py` trajectory-level reward + `TrainRewardCfg`

- [ ] `TrainRewardCfg` dataclass — 每项 shaping 一个标量权重，含 `w_env`（0 = mask env atom / 走 sparse；1 = 启用 env atom）
- [ ] `success_bonus` — 终态 success → +1
- [ ] `step_penalty` — 每 turn 小惩罚（鼓励短轨迹）
- [ ] `format_penalty` — 解析失败惩罚
- [ ] Composition 单测：weighted env atom + weighted trajectory shaping 数值合理

### 1.3 训练 quality

- [ ] 100 → 1000 step 长 run，确认 reward 持续上升
- [ ] Reward ablation：各项 reward 单独消融
- [ ] 7B 模型 baseline（Qwen2.5-VL-7B-Instruct）
- [ ] Eval 接入 `scripts/eval_checkpoint.py`（reuse 现有 `evaluate.py`）

### 1.4 Rollout backend benchmark（vLLM → sglang）

分阶段策略：MVP 用 **vLLM**（verl 默认 + Qwen3.5 官方 recipe），Phase 1 benchmark **sglang** —— 它的 RadixAttention 跨 rollout / 跨 turn 共享 prefix，K×B GRPO multi-turn 场景预期 2-4× 吞吐增益。详情见 [03-references.md](03-references.md) "Inference / Rollout Engines"。

- [ ] vLLM baseline：100 step 训练，记 token/s + wall-clock
- [ ] sglang 同 config 跑 100 step，对比上述指标
- [ ] 若 sglang 显著 win → 切换为 default backend，pin sglang commit hash

## Phase 2 — Multi-task curriculum · primitive: `env.close()` + `gym.make()`

设计：单进程 `env.close()` + `gym.make(<另一 task>)` 切 task（3-10s 摊销）。
理由 → 见 [00-architecture.md](00-architecture.md) §单进程任务切换开销。

- [ ] `close_and_rebuild(new_task)` utility（`train/utils/`）
- [ ] Round-robin scheduler（每 N grad step 切下一个 task）
- [ ] Cross-task eval：训练时定期跑 held-out task
- [ ] (Stretch) UCB / difficulty-proportional task sampling

## Phase 3 — Multi-process · primitive: `@ray.remote` Actor

设计：Ray Actor 包 `SpatialGymVecEnv`，每 task 独占一个 Isaac Sim 进程。
理由 → 见 [00-architecture.md](00-architecture.md) §三阶段升级路径。

- [ ] `IsaacEnvActor`（`@ray.remote(num_gpus=1)`）
- [ ] Multi-actor concurrent batch collection
- [ ] (Stretch) 多机训练 setup

## Cross-phase 维护（每次大改后 check）

- [ ] 更新 `README.md`（CLAUDE.md "Maintenance" 规定）
- [ ] 更新 `SpatialGym_RLTraining/README.md`
- [ ] verl version pin 是否需要 bump → 见 [03-references.md](03-references.md) §Honest Disclaimer
- [ ] 同步本文件状态

## 暂不做（明确 out-of-scope）

- ❌ 同时支持多 RL 库（abstraction layer）
- ❌ HTTP/gRPC env service
- ❌ Manager-based env workflow
- ❌ 改 `BaseVLMEnv` / `BaseSpatialEnv` 接口
- ❌ Day-1 引入 multi-process（Phase 3 才需要）
