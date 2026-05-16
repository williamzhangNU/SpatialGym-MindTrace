# Architecture — Q1–Q4

## Q1 — 架构方案

### 结论
**MVP 阶段 in-process；多任务并发时升级到 Ray Actor；永远不用 HTTP service。**

### 三选项 tradeoff

| 维度 | (a) in-process | (b) HTTP/gRPC service | (c) Ray Actor（多进程但非 service） |
|---|---|---|---|
| 跨进程通信 | 不存在 | 自己写 protocol | `actor.step.remote(x)`，Ray 自动 |
| GPU tensor 传递 | 同进程零开销 | 序列化 → bytes → 反序列化 | Plasma shared memory（同机零拷贝） |
| 协议设计成本 | 0 | 高（schema、版本、错误码、retry） | 0 |
| 多 GPU 资源隔离 | `CUDA_VISIBLE_DEVICES` | 同 Ray | `@ray.remote(num_gpus=…)` 自动 |
| 多机训练 | 不支持 | 支持 | 支持 |
| Isaac Sim singleton 限制 | 单进程只能 1 个 | 每 service 一个 | 每 actor 一个 |
| 调试 | pdb 直达 | 困难 | 中等（actor 内 pdb 直达） |
| 已被 verl/OpenRLHF 使用 | ✓ | ✗ | ✓ |

### 推理重点（关键 3 句）

- **VLM-RL 跟传统 RL 性能特征相反**：VLM generation 5–20s，Isaac Lab step ~33ms。env 占总时间 < 1%，无任何"为了 env 性能跨进程"的理由。
- **真正的解耦是接口隔离，不是进程隔离**：`BaseVLMEnv` 已经 RL-agnostic，加一层 thin adapter 即可，零 RPC。
- **(b) 永远不优于 (c)**：HTTP 模式相对 Ray Actor 没有任何额外收益，只多了协议设计、序列化、状态管理成本。

### 单进程任务切换开销（针对你的多任务担忧）

Isaac Sim 是 `SimulationApp()` singleton，同进程只能 1 个 env 活跃。所以单进程多任务的做法是 **close + 重建**：

| 操作 | 开销 | 用途 |
|---|---|---|
| `env.reset()`（同 task，换 variation） | ~10–50ms | task 内 episode 边界 |
| `env.close()` + `gym.make(<另一 task>)` | ~3–10s | 切换不同 task gym ID |
| Python 进程重启 | ~25s | 永远不需要 |

**单进程 multi-task 完全可行**，前提是 task 切换频率 ≥ 100 gradient step 一次。5s 摊销到 100 step = 50ms/step，可忽略。**每 step 切 task 才不可行**。

### 三阶段升级路径

| 阶段 | 架构 | 进程数 | 触发条件 |
|---|---|---|---|
| **MVP** | 单进程 in-process | 1 | 第一个 paper / 单任务训练 |
| **Phase 2** | 单进程 in-process + 周期性 close/rebuild | 1 | 多任务 curriculum / alternate batch |
| **Phase 3** | Ray Actor（每 task 一 actor） | N | 需要 concurrent step 多 task 或多机训练 |

Phase 1→3 是**纯加法升级**：`SpatialGymVecEnv` 代码完全复用，只是被 `@ray.remote` 包一层。零 day-1 抽象成本。

Phase 3 示例：
```python
@ray.remote(num_gpus=1)
class IsaacEnvActor:
    def __init__(self, task_name: str):
        from isaaclab.app import AppLauncher
        self.app = AppLauncher(headless=True).app  # actor 独享一个 Isaac Sim
        self.env = make_vlm_env(task_name)
    def reset(self): return self.env.reset()
    def step(self, actions): return self.env.step(actions)
```

### GPU 资源分配建议（具体数字）

| 组件 | GPU 占用 |
|---|---|
| Isaac Lab Mental Rotation env | ~2–4 GB |
| Isaac Lab Camera Relocalization | ~4–8 GB |
| VLM 7B（FSDP 训练 + vLLM rollout） | ~30–40 GB |
| VLM 72B | ~140 GB（需 2× H100/H200） |

**反直觉的不对称**：env 占的 GPU 比 VLM 小 10×。不要 over-engineer 资源隔离 — 单卡 80GB 同时跑 VLM 7B + env 是合理 default。

---

## Q2 — RL 库支持

### 结论
**只支持 verl**。需要换库时新增 `<name>_runner.py`，不写 abstraction layer。

### 各库的 env 接口期望

| 库 | env 接口形态 | 适合 VLM-RL? |
|---|---|---|
| **verl** | Python callable / Ray Actor，原生 `agent_loop` 支持 multi-turn | ★★★★★ |
| OpenRLHF | Ray Actor，类似 verl 但 multimodal 滞后 | ★★★★ |
| SkyRL | Python callable，HTTP env 作为 fallback | ★★★ |
| TRL `GRPOTrainer` | `(prompt, reward_func)`，无 env loop | ★★（须 patch multi-turn） |
| rsl_rl / rl_games / skrl | 传统 vector env，假设小 policy | ☆（不适合） |

### 为什么 verl 是首选
- 2026 年 VLM-RL 事实标准（Qwen-VL / InternVL / Llama-4-VL 官方训练代码基础）
- `agent_loop.py` 原生支持 multi-turn，匹配你的 Orchestrator 模式
- GRPO + DAPO + DrGRPO 实现完善
- vLLM `MultiModalData` 接口直接支持 image input

### 为什么不写多库 adapter
- 4 个库的接口差异多到只能抹成 LCD（无法用任何高级特性）
- 真实研究需求 90% 在 verl 内可满足（换算法、换 reward、换 model）
- 写 abstraction 的代码量 > 写 4 份 runner 的代码量

**Risk**: verl main 移动快。**Mitigation**: 项目期间 pin commit hash。

### 关于传统 RL 兼容
**研究阶段不需要**。rsl_rl/rl_games/skrl 给 PPO + MLP 用，跟 VLM policy 不在一个层面。等真要做 small-model baseline 再加。

---

## Q3 — 与 Isaac Lab 原生风格的取舍

### 结论
**完全脱离自己另起一套**（但 fork 命名/目录风格）。

### 三选项

| 选项 | 评价 |
|---|---|
| (a) 完全脱离 | ✓ clean；不被 traditional-RL 假设拖累 |
| (b) 复用 Isaac Lab wrapper 加 VLM-RL 层 | ✗ wrapper 假设 tensor obs + tensor action + dense reward + kHz step，跟 VLM 全反，强行复用 = 全 override |
| (c) Fork wrapper 风格独立维护 | ✗ 维护两套，长期负担 |

### 应该 fork 的部分
- 命名：`SpatialGymVecEnv`、`VLMRLWrapper`
- 目录布局：`source/spatial_gym_train/spatial_gym/train/`，与现有 3 个 extension 平行
- 配置模式：`@dataclass` + `hydra_task_config`（不引入 Hydra dependency）

### 关键洞察
**你已实现的 `BaseVLMEnv` 就是正确方向** — 它已经是 RL-library-agnostic 的 Gymnasium-style 接口。训练那层只需要在它上面套一个 batched-rollout adapter。

---

## Q4 — 多 env / 多进程

### 结论
**研究阶段单进程跑单任务；多任务用 close/rebuild 切换；并发多任务才上 Ray Actor**。

### 三阶段表

| 阶段 | 多任务策略 | 进程数 | 复杂度 |
|---|---|---|---|
| **MVP** | 单任务 | 1 | 低 |
| **Phase 2** | 多任务 curriculum / alternate（每 N step 切 task） | 1 | 低 |
| **Phase 3** | 多任务 concurrent step（混 batch） | N（Ray Actor） | 中 |

**90% 的多任务 paper 用 Phase 2 即可**（共享 policy + 按 task 分阶段训练 + cross-task eval）。

### 异构 env 的统一接口
已天然支持 — `BaseVLMEnv` 是统一接口。Trainer 只要：
```python
envs = {name: make_vlm_env(gym_id) for name, gym_id in tasks.items()}
```
然后按 scheduler 选当前 env。

### 调度策略
- **简单**：round robin（每 N step 切下一个）
- **稍复杂**：按 task 训练进度的反比例采样（难 task 多训）
- **更复杂**：UCB / Thompson sampling（这是 paper 创新点，不是 day-1 基建）

### Phase 3 资源分配

| 方案 | GPU 显存 | 实现复杂度 |
|---|---|---|
| 多 Isaac Sim 进程 via Ray Actor | N× env memory（每个 ~5GB） | 中（Ray 标准用法） |
| Docker 容器隔离 | + 容器 overhead | 高（不需要） |

Ray Actor 是唯一推荐方式 — Vulkan/PhysX context 在每个 actor 内隔离，互不影响。
