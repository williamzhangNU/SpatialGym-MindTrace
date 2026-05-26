# SpatialGym RL Training

给现有 Isaac Lab VLM 评测 codebase 加 RL 训练支持。

**核心决策**：
- 训练库只支持 verl（pin **v0.7.1** commit `bec9ef74`），不写多库 abstraction
- MVP 是 in-process Gymnasium adapter；多任务并发再上 Ray Actor；永远不用 HTTP/gRPC service
- 不动现有 `SpatialGym_IsaacLab/` codebase；新代码 sibling extension `SpatialGym_RLTraining/`

详细架构 → [architecture.md](architecture.md)。verl 集成实现细节 → [verl-design.md](verl-design.md)。Phase 1+ → [roadmap.md](roadmap.md)。torch / vllm / flash-attn 版本 pin + 验证 → [package-versions.md](package-versions.md)。

---

## Phase 0 当前进度

| 阶段 | 状态 | 说明 |
|---|---|---|
| A 本地自检 (A1–A5) | ✅ | train extension 装好；30 unit tests 全过；configs YAML 合法；verl + vLLM 0.11.0 + flash-attn 2.8.3 装在 `spatial_gym`（[package-versions.md](package-versions.md)）|
| B verl demo 跑通 | ⏭ skipped | 不依赖；D2 直接验证 |
| C 真 env K×B 不变式 | ⏳ pending | 需要 GPU（同 D2.5-run） |
| D verl integration code | ✅ | 全部代码已就绪：configs / stub dataset / manager / 多轮 loop / DataProto packing |
| **D2.5-run 5-step dry run** | ⏳ pending | 需 GPU + Qwen3-VL-2B 权重 |
| E1 100-step curve | ⏳ pending | dry run 通过后才跑 |

---

## Phase 0 step-by-step（顺序执行）

> 失败回上一步找根因，不要 try/except 绕过。

### A — 本地自检（无 GPU；已完成）

- [x] **A1** 装 train extension：`pip install -e SpatialGym_RLTraining/source/spatial_gym_train`
- [x] **A2** 30 unit tests 全过：`cd SpatialGym_RLTraining && pytest tests/ -v`（详见 [§附录 测试盘点](#附录--测试盘点)）
- [x] **A3** train extension 与 Isaac Lab 解耦：`python -c "import sys, spatial_gym.train; assert not [m for m in sys.modules if m.startswith(('isaaclab','omni','pxr'))]"`
- [x] **A4** YAML compose 合法 + K×B 对齐：等价于 [§10 P5](verl-design.md#10-开工前-pre-flight)（一行 hydra compose + assert；见 [§附录 Config 调试](#附录--config-调试)）
- [x] **A5** verl + vLLM + flash-attn 装好：`python -c "import verl, vllm, flash_attn; print(verl.__version__, vllm.__version__, flash_attn.__version__)"` → 期望 `0.7.1 0.11.0 2.8.3`。装法 / 为什么这套版本 / 完整验证表 → [package-versions.md](package-versions.md)。

### C — 真 env 上验 GRPO 不变式（需 GPU + AppLauncher）

- [ ] **C1** 同 variation 同初态
  ```python
  # 一次性脚本（AppLauncher 必须先跑）：
  from spatial_gym.train import make_vlm_env
  env = make_vlm_env("SpatialGym-MentalRotation-v0", num_variations=2, num_repeats=4)
  obs, _ = env.reset()
  assert obs["text"][0] == obs["text"][1] == obs["text"][2] == obs["text"][3]
  assert obs["text"][4] != obs["text"][0]
  ```
  Fail → 改 Mental Rotation env，**不动 train 层**

### D — verl 集成（D2.0–D2.5 code 已完成）

[verl-design.md](verl-design.md) 是权威设计。下面只是导航 — 任何"为什么"都到那边查。

| 子步骤 | 产物 | 状态 |
|---|---|---|
| **D2.0** | configs 套用 verl `ppo_trainer.yaml`（hydra searchpath `pkg://verl.trainer.config`） | ✅ P5 验证 |
| **D2.1** | [`scripts/verl/build_stub_dataset.py`](../../SpatialGym_RLTraining/scripts/verl/build_stub_dataset.py) + `data/stub_K4.parquet` | ✅ |
| **D2.2** | [`verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) 薄入口 + `verl/__init__.py` | ✅ |
| **D2.3** | [`verl/tokenization.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/tokenization.py): `conv_to_hf` / `tokenize_convo` / `tokenize_last_user` | ✅ |
| **D2.4** | [`verl/manager.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/manager.py): `_to_agent_loop_output` / `_build_packer` / `_pack_dataproto` | ✅ |
| **D2.5** | `generate_sequences` 完整多轮 loop（design §4 I1–I5 不变式） | ✅ code |

- [ ] **D2.5-run 5-step dry run** — 需 GPU + Qwen3-VL-2B 权重

  前置一次性准备（gitignored，新 checkout / 改 `env.num_variations` 后都要重跑；K 必须与 `env.num_variations` 一致，否则 `verl/utils/dataset/rl_dataset.py` 抛 `FileNotFoundError`）：

  ```bash
  cd SpatialGym_RLTraining
  python scripts/verl/build_stub_dataset.py --K 4 --out data/stub_K4.parquet
  ```

  跑训练：
  ```bash
  python SpatialGym_RLTraining/scripts/verl/train_grpo.py \
      --train_config grpo_mental_rotation \
      --headless \
      trainer.total_training_steps=5
  ```
  Expect：5 gradient step + reward / loss / KL 进 log；wandb 看 `train/*` scalar + `train/turns` / `train/trajectories` tables（含 first/last image，每 5 step 一份）。Fail → systematic-debugging skill。

- **Eval-only**（不更新权重，跑一次 `_validate()` 看 wandb `val/*` panel）— 见 [verl-design.md §13](verl-design.md#13-eval-only)：
  ```bash
  python SpatialGym_RLTraining/scripts/verl/train_grpo.py \
      --train_config grpo_mental_rotation --headless \
      trainer.val_only=true trainer.val_before_train=true
  ```

### E — 第一条 curve

- [ ] **E1** 100-step 训练（同上 + `trainer.total_training_steps=100`）— reward 有上升趋势即过关
- [ ] **E2** 截图归档到 `docs/training/results/`；本文件状态行更新 → Phase 0 收官 → [roadmap.md](roadmap.md) Phase 1

---

## Wandb 使用

verl 默认 `trainer.logger: ["console","wandb"]`（继承 `ppo_trainer.yaml`），开训前需要一次性 login。

```bash
wandb login              # 输入 API key，存到 ~/.netrc
# 或 CI/无交互：export WANDB_API_KEY=xxxx
```

- **看结果**：run 启动 stdout 会 print 一个 wandb URL；也可直接去 `wandb.ai/<entity>/<project>/<experiment>`。`project` / `experiment` 由 [`trainer.project_name`](../../SpatialGym_RLTraining/configs/_base/grpo_base.yaml) + `trainer.experiment_name` 控制
- **关掉 wandb**（本地烟测、CI）：`WANDB_MODE=disabled` 或 CLI `trainer.logger=[console]`
- **离线**（无外网）：`WANDB_MODE=offline` → 写本地 `wandb/offline-run-*`，事后 `wandb sync` 上传
- **切后端**（swanlab / mlflow / trackio）：CLI `trainer.logger=[console,swanlab]` — verl 原生支持，详见 [verl-design.md §12.3](verl-design.md#123-配置开关)

SpatialGym 额外推上去的 panel（[`wandb_logging.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/wandb_logging.py)）— train 与 val 共用同一份配置，按 prefix 分 panel：

| Panel | 频率 | 内容 |
|---|---|---|
| `{train,val}/success_rate` 等 scalars | 每 step | success rate / mean turns / format failure rate ... |
| `{train,val}/turns` table | `wandb.log_table_freq` step 一次 | per-(env, turn) raw_text + parsed_action + reward |
| `{train,val}/trajectories` table | 同上 | per-rollout first/last image + 总 reward |
| `{train,val}/image_gallery` table | `wandb.save_artifact_freq` step 一次（0 = 关） | per-image 全量；大 run 慎开 |

CLI 临时改 cadence：`wandb.log_table_freq=1 wandb.save_artifact_freq=10`。

---

## 🚫 反模式（不要做）

| 类别 | 不要做 |
|---|---|
| 框架范围 | 同时支持 verl + OpenRLHF + TRL；写 HTTP/gRPC server；写 framework-agnostic abstraction |
| 规模冒进 | 一上来上 72B 模型；一上来多任务 / 多进程 |
| 接口稳定性 | 改 `BaseVLMEnv` / `BaseSpatialEnv` 接口 |
| 依赖方向 | 让 train 依赖 `MultiTurnOrchestrator` class（共享 helper 走 `spatial_gym.protocol`，**不复制**） |
| 重复定义 | 在 train 重复定义 `protocol/core` 已有的 dataclass（如 `TurnRecord`）— 直接 import 复用 |
| 验证侥幸 | 把 commit 历史的 "30 tests 通过" 当成 "你机器上通过" — A2 就是为这条存在 |

---

## 已提交代码盘点

| 模块 | 作用 |
|---|---|
| [`protocol.py`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) | namespace-root 纯 Python 契约层：常量 `IMAGE_PLACEHOLDER`/`NOOP`；类型 `MessageContent`/`Message`/`Conversation`/`VLMAgent`/`TurnRecord`；工厂 `init_conversation`/`append_*`/`make_turn_record` |
| [`train/gym_adapter.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/gym_adapter.py) | `SpatialGymVecEnv` 把 `BaseVLMEnv` 包成 batched + monotone `active_mask` + 暴露 `system_prompt`/`null_action`/`num_repeats`/`variation_id` |
| [`train/reward.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/reward.py) | `TrainRewardCfg`（4 weights：`w_env`/`w_success`/`w_step`/`w_format`）+ `compute_trajectory_reward(turns, cfg)` pure function |
| [`train/rollout_collector.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/rollout_collector.py) | `Rollout` dataclass + `RolloutCollector.collect(vlm, max_turns)`；emit text-level rollouts（非-verl 路径，eval/benchmark 用） |
| [`train/wandb_logging.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/wandb_logging.py) | `summarize_rollouts` + `log_rollouts` — scalars + turn/trajectory `wandb.Table`（含 first/last image）；train + eval 共用（详见 [verl-design.md §12](verl-design.md#12-wandb-rollout-logging)） |
| [`train/hydra_decorator.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/hydra_decorator.py) | `@hydra_train_config(config_name)` + `resolve_env_cfg(task_id, cfg_env)` |
| [`train/verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) | verl 入口：`main(task_id, cfg)` — 唯一 import verl 的 top-level 文件 |
| [`train/verl/`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/) | verl 集成子包：`manager.py` (`SpatialGymAgentLoopManager` + `_RolloutTokens`) + `tokenization.py` |
| `configs/_base/grpo_base.yaml` + `configs/grpo_mental_rotation.yaml` | 继承 verl `ppo_trainer.yaml`；Qwen3-VL-2B + vLLM tp=1；`rollout.n=B` 由 env K×B 对齐 |
| [`scripts/verl/train_grpo.py`](../../SpatialGym_RLTraining/scripts/verl/train_grpo.py) | 入口：AppLauncher → import figural/environmental → import `verl_runner.main` |
| [`scripts/verl/build_stub_dataset.py`](../../SpatialGym_RLTraining/scripts/verl/build_stub_dataset.py) | 占位 parquet 生成器 |

---

## 附录 — 测试盘点

30 个 unit tests（A2 失败时查表）。

### `tests/test_gym_adapter.py` — 7 tests

> **最严重的红**：`test_same_variation_same_initial_state`（断 GRPO 分组）/ `test_inactive_envs_receive_null_action`（断 latch → reward / format penalty 双计）

| 测试 | 守什么不变式 |
|---|---|
| `test_reset_returns_batched_obs` | reset 返回 K×B = 2×4 = 8-env batched obs；`active_mask` 全 True；info 含 `valid` |
| `test_step_returns_per_env_rewards` | step 返回 per-env `(obs, rewards, terminated, truncated)` 张量 shape 正确 |
| `test_active_mask_updates_on_done` | 发 `done` 的 env 进入 inactive，其它保持 active |
| `test_inactive_envs_receive_null_action` | inactive env 即使外面发非 noop，wrapper 也补 `null_action`（counter 不前进） |
| `test_system_prompt_exposed` | `env.system_prompt` 透传到 `BaseVLMEnv.get_system_prompt()` |
| `test_same_variation_same_initial_state` | **GRPO 关键**：同 variation 的 B 个 env reset 后 obs 文本相同 |
| `test_correct_done_yields_reward` | env-side reward 正确归到每个 slot |

### `tests/test_reward.py` — 8 tests

> **最严重的红**：`test_mask_env_atom_via_w_env_zero`（reward 一旦分支化，未来加变体就要碰 train 层）

| 测试 | 守什么语义 |
|---|---|
| `test_default_cfg_zero_weights_yields_env_atom_only` | default `w_env=1` 其它 0 ⇒ total = ∑ env atoms |
| `test_success_bonus_added_once_at_terminal` | `w_success=1` 只在 terminal turn 加 +1 一次 |
| `test_step_penalty_per_real_turn` | step penalty 按 `parsed_action != noop` 计数 |
| `test_format_penalty_per_unparseable_turn` | parse 失败每条 -0.1 |
| `test_mask_env_atom_via_w_env_zero` | `w_env=0` 与 sparse 同代码路径 |
| `test_weighted_combination` | 4 项加权和与手算一致 |
| `test_empty_trajectory_returns_zero` | 空 turns ⇒ 0（不要 NaN） |
| `test_success_bonus_not_applied_on_truncation` | truncation ≠ success |

### `tests/test_rollout_collector.py` — 7 tests

> **最严重的红**：`test_variation_ids_grouped_by_num_repeats`（分组键算错 → `(r-μ)/σ` 归一化全错 → 整个 GRPO 训练目标都是错的）

| 测试 | 守什么语义 |
|---|---|
| `test_collect_returns_one_rollout_per_env` | K×B 个 env ⇒ K×B 条 `Rollout` |
| `test_variation_ids_grouped_by_num_repeats` | **GRPO 分组键唯一源**：`variation_id = env_idx // num_repeats` |
| `test_success_propagates_to_rollout` | env-side reward 透传 |
| `test_done_envs_dont_extend_conversation` | done 的 env conversation 长度冻结 |
| `test_turns_match_turnrecord_schema` | 每条 turn 含 `protocol.TurnRecord` 全部 7 字段 |
| `test_conversation_grows_with_turns` | 对话长度公式 |
| `test_reward_uses_train_reward_cfg` | reward 用 `TrainRewardCfg` 算 |

### `tests/test_wandb_logging.py` — 8 tests

> 守 train+eval 共用的 rollout logger 不漂移。`log_rollouts` 在 wandb 没起时静默 no-op；`select_diverse` 守 variation 多样性。

| 测试 | 守什么语义 |
|---|---|
| `test_summarize_empty_returns_empty_dict` | 空 rollouts ⇒ 空 dict（callers 不会拿到 NaN） |
| `test_summarize_aggregates_match_hand_calc` | 6 个 scalar 手算 fixture 完全对得上 |
| `test_log_rollouts_noop_without_wandb_run` | `wandb.run is None` 静默 no-op（callers 不用 guard） |
| `test_select_diverse_picks_one_per_variation` | K=2 B=4 ⇒ `max_envs=2` 每 variation 取首 rollout |
| `test_select_diverse_caps_at_num_variations` | `max_envs > #variations` 不重复采样 |
| `test_turn_table_shape_and_diversity` | turn table 列固定 + variation-diverse 守 |
| `test_trajectory_table_caps_by_max_envs` | trajectory table 行 ≤ `max_envs` |
| `test_image_gallery_one_row_per_image` | gallery table 每张图一行 |

---

## 附录 — Config 调试

A4（YAML compose + K×B 对齐）现归 [§10 pre-flight P5](verl-design.md#10-开工前-pre-flight) 一行 inline 脚本守住：

```bash
cd SpatialGym_RLTraining && python -c "
from spatial_gym.train.hydra_decorator import hydra_train_config
@hydra_train_config(config_name='grpo_mental_rotation')
def f(cfg):
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 1
    assert cfg.actor_rollout_ref.rollout.n == cfg.env.num_repeats
    assert cfg.actor_rollout_ref.rollout.val_kwargs.n == cfg.env.num_repeats
    assert cfg.algorithm.adv_estimator == 'grpo'
    assert cfg.actor_rollout_ref.rollout.agent.agent_loop_manager_class.endswith('SpatialGymAgentLoopManager')
    print('ok')
f()"
```

`env_cfg` dataclass 物化（需 AppLauncher）走 `verl_runner.main` 的 `resolve_env_cfg(task_id, cfg.env)`；不变式由其内部两条 assert 守（`env.num_repeats == rollout.n == val_kwargs.n` 和 `train.max_turns >= env.max_episode_steps`）。
