# Roadmap & References

Phase-level 长期 track（living）+ verl pin + external references。Phase 0 sprint → [README.md](README.md)。

状态标记：`[ ]` 未开始 · `[~]` 进行中 · `[x]` 完成。

---

## Phase 概览

每个 phase 由其主导的"环境切换 primitive"区分；primitive 决定了进程模型和任务支持的形态。

| Phase | 进程数 | 关键 primitive | 任务形态 | 主要工作 |
|---|---|---|---|---|
| **0 — MVP** | 1 | `env.reset()`（variation 级 partial reset） | 单 task | 跑通 verl + GRPO，第一条 curve |
| **1 — Reward & quality** | 1 | `env.reset()`（同上） | 单 task | reward registry + train shaping + sglang benchmark |
| **2 — Multi-task curriculum** | 1 | `env.close()` + `gym.make(<新 task>)` | 多 task（顺序，每 N grad step 切） | curriculum scheduler |
| **3 — Multi-process** | N | `@ray.remote` IsaacEnvActor | 多 task（并发） | Ray actor 包 `SpatialGymVecEnv` |

每个 phase 是上一阶段的纯加法升级 — primitive 换了，前一阶段的代码不动。

---

## Phase 0 — MVP · primitive: `env.reset()`

目标：verl + Mental Rotation GRPO 跑通，第一条 reward 上升 curve。Sprint detail → [README.md](README.md)。

- [~] 代码侧完成（gym_adapter / reward / rollout_collector / wandb_logging / verl_runner + verl 子包 (manager + tokenization + logging_hook) / configs + protocol 契约层 + 30/30 tests + verl 集成全部 D2.0–D2.5 code 就绪）
- [ ] D2.5-run 5-step dry run（需 GPU + Qwen3-VL-2B 权重）
- [ ] E1 100-step curve
- [ ] Phase 0 全部完成 → MVP 1.0

---

## Phase 1 — Reward & training quality · primitive: `env.reset()`

### 1.1 每 task 的 env-side reward registry

现状：所有 task 用 `return torch.zeros(self.num_envs, device=self.device)` 占位。设计哲学（两层 switch）→ [architecture.md §5 `reward.py`](architecture.md#reward.py--trajectory-level-reward-组合)。

**先做（cross-task 一次性）**：在每个 task 的 `*EnvCfg` 上加 `reward_name: str = "sparse"`，`_get_rewards` 按它 dispatch 到 registry。

每 task 至少注册：
- `"sparse"`（success → 1, else 0）作为兜底
- 一个 task-natural shaping（按 task 语义命名，如 `neg_angle` / `pose_distance` / `coverage`）

- [ ] `MentalRotation` — `sparse` + 基于 goal quat 夹角的 shaping
- [ ] `ActiveClosure` — `sparse` 兜底（perception 任务无 natural distance；可选 `reveal_progress`）
- [ ] `PerspectiveTaking` — `sparse` + (az, el) grid distance
- [ ] `SpatialRelation` — `sparse` + constraints 满足比例
- [ ] `CameraRelocalization` — `sparse` + pose distance
- [ ] `NovelPathDiscovery` — `sparse` + coverage（exploration 任务）

### 1.2 `train/reward.py` trajectory-level reward 实装

- [x] `TrainRewardCfg` dataclass — 每项 shaping 一个标量权重，含 `w_env`（0 = mask env atom / 走 sparse；1 = 启用 env atom）
- [x] `success_bonus` / `step_penalty` / `format_penalty`
- [x] Composition 单测（8 个 unit tests）

### 1.3 训练 quality

- [ ] 100 → 1000 step 长 run，确认 reward 持续上升
- [ ] Reward ablation：各项 reward 单独消融
- [ ] 7B 模型 baseline（Qwen2.5-VL-7B-Instruct）
- [ ] Eval 接入 `scripts/eval_checkpoint.py`（reuse 现有 `evaluate.py`）

### 1.4 Rollout backend benchmark（vLLM → sglang）

分阶段策略：MVP 用 **vLLM**（verl 默认 + Qwen3.5 官方 recipe）；Phase 1 benchmark **sglang** — 它的 RadixAttention 跨 rollout / 跨 turn 共享 prefix，K×B GRPO multi-turn 场景预期 2-4× 吞吐增益。

- [ ] vLLM baseline：100 step 训练，记 token/s + wall-clock
- [ ] sglang 同 config 跑 100 step，对比上述指标
- [ ] 若 sglang 显著 win → 切换为 default backend，pin sglang commit hash

---

## Phase 2 — Multi-task curriculum · primitive: `env.close()` + `gym.make()`

设计：单进程 `env.close()` + `gym.make(<另一 task>)` 切 task（3-10s 摊销）。理由 → [architecture.md §1 单进程任务切换开销](architecture.md#单进程任务切换开销针对多任务担忧)。

- [ ] `close_and_rebuild(new_task)` utility（`train/utils/`）
- [ ] Round-robin scheduler（每 N grad step 切下一个 task）
- [ ] Cross-task eval：训练时定期跑 held-out task
- [ ] (Stretch) UCB / difficulty-proportional task sampling

---

## Phase 3 — Multi-process · primitive: `@ray.remote` Actor

设计：Ray Actor 包 `SpatialGymVecEnv`，每 task 独占一个 Isaac Sim 进程。理由 → [architecture.md §1 升级路径](architecture.md#升级路径)。

- [ ] `IsaacEnvActor`（`@ray.remote(num_gpus=1)`）
- [ ] Multi-actor concurrent batch collection
- [ ] (Stretch) 多机训练 setup

---

## Cross-phase 维护（每次大改后 check）

- [ ] 更新 `README.md`（CLAUDE.md "Maintenance" 规定）
- [ ] 更新 `SpatialGym_RLTraining/README.md`
- [ ] verl version pin 是否需要 bump → 见 [§verl pin 选择理由](#verl-pin-选择理由)
- [ ] 同步本文件状态

---

## 暂不做（明确 out-of-scope）

- ❌ 同时支持多 RL 库（abstraction layer）
- ❌ HTTP/gRPC env service
- ❌ Manager-based env workflow
- ❌ 改 `BaseVLMEnv` / `BaseSpatialEnv` 接口
- ❌ Day-1 引入 multi-process（Phase 3 才需要）

---

## verl pin 选择理由

**`bec9ef74768dd201881cd4e54cd0385e87caae27`** = tag `v0.7.1`，2026-03-16 release。

- 带 tag 的稳定 release，不是 main HEAD
- release notes 标 FSDP + Megatron production-ready
- 自带 Qwen3-VL-8B / Qwen3-VL-30B 的 GRPO 训练脚本（FSDP + vLLM 后端）
- 含 vLLM 0.17.0 + SGLang 0.5.9 集成

VLM-RL 是 2025–2026 演进非常快的领域，verl main 每月都有 breaking change：
- 项目期间 pin commit hash（`pip install verl@<sha>`）
- 不追最新 main
- 项目周期 > 6 个月 → 预算 2 周做 verl 升级

Bump 流程同步更新：
- `SpatialGym_RLTraining/README.md` § verl version pin
- `SpatialGym_RLTraining/source/spatial_gym_train/pyproject.toml`

---

## External References

### RL Training Frameworks

| 项目 | URL | 相关度 | 备注 |
|---|---|---|---|
| **verl** | github.com/volcengine/verl | ★★★★★ | ByteDance，2026 VLM-RL 主流。Multi-turn agent loop 原生支持。**首选**。 |
| OpenRLHF | github.com/OpenRLHF/OpenRLHF | ★★★★ | Ray-based 替代品。多模态支持稍晚。 |
| SkyRL | github.com/NovaSky-AI/SkyRL | ★★★ | Berkeley，专为 agent / multi-turn 设计。支持 HTTP env。 |
| TRL `GRPOTrainer` | huggingface.co/docs/trl/grpo_trainer | ★★ | 简单但只接 `(prompt, reward_func)`。 |
| AReaL | github.com/inclusionAI/AReaL | ★★ | Async RL，吞吐高。 |
| oat | github.com/sail-sg/oat | ★★ | Sea AI lab，简洁。 |
| rsl_rl / rl_games / skrl | Isaac Lab built-in wrappers | ☆ | 传统 RL，对 VLM 不适用。 |

### Inference / Rollout Engines

| 项目 | URL | 用途 |
|---|---|---|
| **vLLM** | github.com/vllm-project/vllm | MVP default；verl 一类公民；Qwen3.5 有官方 recipe |
| **sglang** | github.com/sgl-project/sglang | Phase 1+ multi-turn 优化候选；verl 2025 Q3+ 官方支持 |
| LMDeploy | github.com/InternLM/lmdeploy | InternVL 官方推理引擎；备选 |

### Algorithms / Papers

#### GRPO 与变体

- **DeepSeek-Math**（2024）：GRPO 原始论文
- **DeepSeek-R1**（2025）：GRPO + rule-based reward
- **DAPO**（ByteDance，2025）：Decoupled Clip and Dynamic Sampling — GRPO 改进
- **RLOO**（TRL）：GRPO 的简化版

#### Multi-modal RL

- **Qwen2.5-VL technical report**（2025）
- **InternVL 2.5 / 3** technical reports
- **Llama 4 Vision** technical report（2026 Q1）

#### Multi-turn agent RL

- WebShop / WebArena 系列
- GAIA / OS-World 系列
- Voyager / AutoGen RL 系列

#### Spatial cognition specific（reward 设计可借鉴）

- EmbodiedScan, 3D-VLA, SpatialBot, SpatialVLM
- R1-VL family（2026）

### Isaac Lab

| 资源 | URL |
|---|---|
| Direct workflow 文档 | isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.envs.html |
| Multi-instance（Phase 3 才需要） | docs.omniverse.nvidia.com/isaacsim/latest/installation/multi_instance.html |

### 现有 codebase 重点文件

| 文件 | 用途 |
|---|---|
| [vlm_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/vlm_env.py) | `BaseVLMEnv` 接口（training adapter 包装它） |
| [orchestrator.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/orchestrator.py) | eval-only |
| [base_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/base_env.py) | K×B 实现，`_variation_ids` 对齐 GRPO group |
| [protocol.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) | namespace-root 契约层（`Conversation` / `Message` 类型 + factory + constants） |
