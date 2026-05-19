# References

> 2026 年 VLM-RL 训练相关的论文、repo、blog。每条标注**相关度**。

## RL Training Frameworks

| 项目 | URL | 相关度 | 备注 |
|---|---|---|---|
| **verl** | github.com/volcengine/verl | ★★★★★ | ByteDance，2026 VLM-RL 主流。Multi-turn agent loop 原生支持。**首选**。 |
| OpenRLHF | github.com/OpenRLHF/OpenRLHF | ★★★★ | Ray-based 替代品。多模态支持稍晚。 |
| SkyRL | github.com/NovaSky-AI/SkyRL | ★★★ | Berkeley，专为 agent / multi-turn 设计。支持 HTTP env。 |
| TRL `GRPOTrainer` | huggingface.co/docs/trl/grpo_trainer | ★★ | 简单但只接 `(prompt, reward_func)`。 |
| AReaL | github.com/inclusionAI/AReaL | ★★ | Async RL，吞吐高。 |
| oat | github.com/sail-sg/oat | ★★ | Sea AI lab，简洁。 |
| rsl_rl / rl_games / skrl | Isaac Lab built-in wrappers | ☆ | 传统 RL，对 VLM 不适用。 |

## Inference / Rollout Engines

Backend 分阶段策略（vLLM → sglang benchmark）见 [00-roadmap.md](00-roadmap.md) §1.4。

| 项目 | URL | 用途 |
|---|---|---|
| **vLLM** | github.com/vllm-project/vllm | MVP default；verl 一类公民；Qwen3.5 有官方 recipe |
| **sglang** | github.com/sgl-project/sglang | Phase 1+ multi-turn 优化候选（RadixAttention 跨 rollout/turn 共享 prefix）；verl 2025 Q3+ 官方支持 |
| LMDeploy | github.com/InternLM/lmdeploy | InternVL 官方推理引擎；备选 |

## Algorithms / Papers

### GRPO 与变体
- **DeepSeek-Math**（2024）：GRPO 原始论文
- **DeepSeek-R1**（2025）：GRPO + rule-based reward
- **DAPO**（ByteDance，2025）：Decoupled Clip and Dynamic Sampling — GRPO 改进
- **RLOO**（TRL）：GRPO 的简化版

### Multi-modal RL
- **Qwen2.5-VL technical report**（2025）
- **InternVL 2.5 / 3** technical reports
- **Llama 4 Vision** technical report（2026 Q1）

### Multi-turn agent RL
- WebShop / WebArena 系列
- GAIA / OS-World 系列
- Voyager / AutoGen RL 系列

### Spatial cognition specific（reward 设计可借鉴）
- EmbodiedScan, 3D-VLA, SpatialBot, SpatialVLM
- R1-VL family（2026）

## Isaac Lab

| 资源 | URL |
|---|---|
| Direct workflow 文档 | isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.envs.html |
| Multi-instance（Phase 3 才需要） | docs.omniverse.nvidia.com/isaacsim/latest/installation/multi_instance.html |

## 现有 codebase 重点文件

| 文件 | 用途 |
|---|---|
| [vlm_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/vlm_env.py) | `BaseVLMEnv` 接口（training adapter 包装它） |
| [orchestrator.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/orchestrator.py) | eval-only；training 复制 `_build_user_content` 不依赖 |
| [base_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/base_env.py) | K×B 实现，`_variation_ids` 对齐 GRPO group |
| [agents/vlm_agent.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/agents/vlm_agent.py) | `Conversation` / `Message` 类型 |

## Honest Disclaimer

VLM-RL 是 2025–2026 演进非常快的领域。verl main 每月都有 breaking change：
- 项目期间 **pin commit hash**（`pip install verl@<sha>`）
- 不追最新 main
- 项目周期 > 6 个月 → 预算 2 周做 verl 升级

### Phase 0 pin

**`bec9ef74768dd201881cd4e54cd0385e87caae27`** = tag `v0.7.1`，2026-03-16 release。

选择理由：
- 是带 tag 的稳定 release，不是 main HEAD；release notes 标 FSDP + Megatron production-ready
- 自带 Qwen3-VL-8B / Qwen3-VL-30B 的 GRPO 训练脚本（FSDP + vLLM 后端）
- 含 vLLM 0.17.0 + SGLang 0.5.9 集成，匹配 [00-roadmap.md](00-roadmap.md) §1.4 的 backend benchmark 路径

Bump 流程：见 [00-roadmap.md](00-roadmap.md) §Cross-phase 维护。同步更新：
- `SpatialGym_RLTraining/README.md` § verl version pin
- `SpatialGym_RLTraining/configs/_base/grpo_base.yaml` 末尾的 `verl_commit:` 字段
- `docs/training/01-phase0-checklist.md` §Scaffold
