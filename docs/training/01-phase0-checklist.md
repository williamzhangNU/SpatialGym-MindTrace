# Phase 0 MVP Checklist

> 目标：跑通 verl + Mental Rotation GRPO，得到第一条 training curve。
> 假设：MVP 阶段，单进程，单任务。Phase 1+ 长期 track → [00-roadmap.md](00-roadmap.md)。

## Scaffold

- [ ] `git checkout main && git pull && git checkout -b rl-training`
- [ ] 建 sibling extension 目录：
  ```
  SpatialGym_RLTraining/
    pyproject.toml
    source/spatial_gym_train/spatial_gym/train/__init__.py
    scripts/, configs/, tests/
  ```
- [ ] `pip install -e SpatialGym_RLTraining/source/spatial_gym_train`
- [ ] 验证：`python -c "import spatial_gym.train"` 不报错
- [ ] 装 verl（pin 一个 commit hash 给整个项目用）：
  ```bash
  pip install "verl @ git+https://github.com/volcengine/verl@<sha>"
  pip install vllm
  ```
- [ ] 跑一遍 verl 自己的 GRPO example（不接 SpatialGym）确认 verl 能跑
- [ ] **Commit**：`feat(train): scaffold spatial_gym_train extension`

## Gymnasium Adapter

- [ ] **先写测试**：`tests/test_gym_adapter.py`
  ```python
  def test_reset_returns_batched_obs():
      env = SpatialGymVecEnv(make_vlm_env("SpatialGym-MentalRotation-v0",
                                           num_variations=2, num_repeats=2))
      obs, info = env.reset()
      assert len(obs["text"]) == 4 and len(obs["image"]) == 4

  def test_step_returns_per_env_rewards():
      env = SpatialGymVecEnv(...)
      _, info = env.reset()
      obs, rew, term, trunc, info = env.step(["noop"] * env.num_envs)
      assert rew.shape == (env.num_envs,)
  ```
- [ ] **验证：测试 fail**
- [ ] **实现** `gym_adapter.py:SpatialGymVecEnv` — 包 `BaseVLMEnv`：batched reset/step + active mask + 暴露 system_prompt
- [ ] **测试 pass**
- [ ] **Commit**：`feat(train): SpatialGymVecEnv adapter`

## Reward + 验证 GRPO group 性质

- [ ] 实现 `reward.py`：
  - `episode_success_reward` — 终态成功 → 1.0，否则 0.0
  - `step_penalty_reward` — 每 turn -0.01（鼓励短轨迹）
  - `format_compliance_reward` — 解析失败 → -0.1
- [ ] **验证 GRPO 关键不变式**：同一 `variation_id` 的 B 个 env reset 后初始状态相同：
  ```python
  def test_same_variation_same_initial_state():
      env = make_vlm_env("SpatialGym-MentalRotation-v0",
                         num_variations=2, num_repeats=4)
      obs, _ = env.reset()
      # env 0..3 是 variation 0；4..7 是 variation 1
      assert obs["text"][0] == obs["text"][1] == obs["text"][2] == obs["text"][3]
      assert obs["text"][4] != obs["text"][0]
  ```
  如失败 → 是 task 实现的 bug，需要修该 task（不影响整体设计）。
- [ ] **Commit**：`feat(train): reward functions + variation determinism test`

## Rollout Collector

- [ ] **抽离** `orchestrator.py` 顶部 module-level pure helper（`_build_user_content` 等）到新文件 `spatial_gym/core/conversation_builder.py`；orchestrator 改为从该模块 import；train 也从该模块 import — **不在 train 复制**
- [ ] **实现** `rollout_collector.py:RolloutCollector` + `Rollout` dataclass — 复用现有 `spatial_gym.core.TurnRecord`（已含 turn / raw_text / parsed_action / reward / terminated / truncated / success），**不另起新类**
  - 用 `RandomAgent` 当 mock policy_fn 先跑通流程
  - 输出 `list[Rollout]`（含 prompt_ids, response_ids, reward, success, turns: list[TurnRecord]）
  - **关键**：response_mask 标记哪些 token 计 loss（assistant turn 全标 1，user/system 全标 0）
- [ ] **测试**：用 RandomAgent 收 8 个 rollout，验证 shape 正确
- [ ] **Commit**：`feat(train): rollout collector`

## verl 集成 + dry run

- [ ] 读 `verl/examples/agent_loop/` 找最接近的 multi-turn example
- [ ] **钉死 env 对接形态**（callable / Ray Actor / `AgentLoopBase` subclass 三选一）→ 一句话 ADR 写进 [02-directory-structure.md](02-directory-structure.md) §3 `verl_runner.py` 段
- [ ] **实现** `verl_runner.py:main(cfg)` — 装配 `SpatialGymVecEnv` + `RolloutCollector` + `TrainRewardCfg`，注册成 verl 期望的 env type 并调 `GRPOTrainer.fit()`
- [ ] 写最小 verl config `configs/grpo_mental_rotation.yaml`：
  - **Actor model**: `Qwen3-VL-2B-Instruct`（dense 2B，单卡显存友好；verl Qwen 系列支持成熟）
    - Fallback：若 verl 当前 release 对 Qwen3-VL 有 issue → `Qwen2.5-VL-3B-Instruct`（verl 一类公民）
    - 不用 `Qwen3.5-0.8B`：sparse MoE + Gated Delta Networks 新架构，verl FSDP 路径未明确验证
  - rollout: vLLM, tensor_parallel=1（sglang 留到 Phase 1 benchmark，见 [00-roadmap.md](00-roadmap.md) §1.4）
  - **GRPO group_size = `env.num_repeats`**（这是关键对齐点）
  - num_variations 决定每 gradient step 的 unique prompt 数
- [ ] 跑 5 step dry run：
  ```bash
  python scripts/train_grpo.py --config configs/grpo_mental_rotation.yaml \
      trainer.max_steps=5 actor.model=Qwen/Qwen3-VL-2B-Instruct
  ```
- [ ] 期望看到：rollout 不崩、reward shape 正确、第一个 gradient step 完成
- [ ] **失败时**：用 systematic-debugging skill 排查；**不要**加 try/except 绕过
- [ ] **Commit**：`feat(train): first end-to-end GRPO step`

## 100 step run + 文档

- [ ] 跑 100 step 训练，确认 reward 有上升趋势（不要求收敛 / SOTA）
- [ ] 截图存到 `docs/training/results/2026-05-mental-rotation-first-run.png`
- [ ] 写 `SpatialGym_RLTraining/README.md`（如何启动、配置在哪、log 在哪）
- [ ] **Commit**：`docs(train): MVP results`
- [ ] **不**急着 merge 回 main — 让分支独立迭代到 paper-quality 再 squash merge

## 应有的产出

- 工作的 verl + Mental Rotation GRPO pipeline
- 可复现的 reward 上升 curve
- `SpatialGym_RLTraining/` 完整骨架
- **`SpatialGym_IsaacLab/` 下 0 行修改**

## 反模式 — 不要做这些

- ❌ 同时支持 verl + OpenRLHF + TRL
- ❌ 写 HTTP/gRPC server
- ❌ 写 generic "training framework abstraction"
- ❌ 一上来就上 72B 模型
- ❌ 一上来处理多任务 / 多进程
- ❌ 改 `BaseVLMEnv` 接口
- ❌ 让 train 依赖 `MultiTurnOrchestrator` **class**（它绑 `agent.act()` 同步接口）— 但 orchestrator.py 顶部的 module-level pure helper 应抽到 `core/` 共享，**不复制**
- ❌ 在 train 重复定义 `core/` 已有的 dataclass（如 `TurnRecord`）— 直接 import 复用
