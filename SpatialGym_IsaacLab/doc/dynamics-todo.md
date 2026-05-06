# Dynamics 模块 TODO

> 模块设计与用法见 [README — Forward Dynamics + Multiple Choice](../../README.md#forward-dynamics--multiple-choice-fd-mc)。
> 调试 / 验证手册见 [`dynamics-debugging.md`](dynamics-debugging.md)。
> 本文件只追踪未完成项。

## 已完成（Prompt + 解析改进 + 类层级重构，2026-05-06）

- [x] `BaseTaskGraph.action_help`（可选 glossary）+ FD-MC system prompt `{action_help}` 占位符注入；`MentalRotationGraph.action_help` 由 `ACTION_HELP_TEMPLATE` 派生，task env system prompt 也复用同一常量 → action 描述只在 `mental_rotation/constants.py` 维护
- [x] `core/utils/answer_tag.py`：`<answer>` 协议两端（`extract_answer_tag` + `ANSWER_TAG_INSTRUCTION` + `with_answer_tag`）放一起。FD-MC `_parse_letter`（已合并 tag/full-text 双循环）/ MR `parse_action` 都优先取 tag、失败回落原 regex
- [x] **类层级重构**：`BaseVLMEnv`（最小抽象，符合 Base*=abstract 约定）→ `BaseMultiTurnVLMEnv`（多轮 tensor-step 抽象）→ task env subclasses。`VLMForwardDynamicsMCEnv` 改成 `BaseVLMEnv` 子类，复用 `num_envs` / `task_name` / `get_system_prompt`（自动 `<answer>` 追加）。`get_system_prompt` 模式：`super().format(action_help=, letters=, n_choices=)`。Orchestrator / random_agent 类型签名 `BaseVLMEnv`（覆盖两个子树）
- [x] FD-MC system prompt 加 `{letters}` / `{n_choices}`：明确告诉模型 "Pick exactly one of A, B, C, D"；`_format_question` options 各占一行
- [x] 注释精简：删 `mental_rotation_env.py` / `vlm_env_cfg.py` / `forward_mc.py` 中重复 docstring / 编辑式注释

## 端到端验证（前置：Isaac Lab 环境）

- [ ] FD-MC 单步：`python scripts/run_forward_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless`
- [ ] FD-MC 多步：把 `path_length_range` 改成 `(2, 3)`，确认 `query.action.name` 含 `→`、渲染数仍为 D + 2
- [ ] FD-MC `--agent api`：检查 system prompt 末尾包含 "Action vocabulary:" 段，user prompt 选项分多行；模型输出含 `<answer>X</answer>` 时正确解析

## 其他 task 接入 FD-MC

> 每个 task 都要做 task-specific 决策（state payload / edge 集合 / distractor 策略），不是机械重复。接入步骤见 README 的 "To opt a new task in"。
> **新增任务必须**：①在 task graph 上设 `action_help`（参考 MR 的 `ACTION_HELP_TEMPLATE` 模式，task env 与 graph 共享单一常量）；②`parse_action` 用 `core/utils/parse.extract_answer_tag` 优先解析 tag、失败再回落 task-specific regex。Base 已自动追加 `<answer>` 输出说明，task 模板不必重写。

- [ ] **PerspectiveTaking** —— state = `(agent_az_idx, agent_el_idx, target_az_idx, target_el_idx)`；edges = 视点位移
- [ ] **ActiveClosure** —— state = `(current_view, submitted_label_idx)`；edges = 视图切换 / label 提交
- [ ] **SpatialRelation** —— state = target placement tuple；edges = 物体放置动作
- [ ] **CameraRelocalization** —— state = camera SE(3)；edges = 离散位姿动作
- [ ] **NovelPathDiscovery** —— state = agent SE(2) + visited mask；edges = 导航动作

## Task-side 约定（含"非法动作"概念的 task 必须支持）

> MR 不需要这两条（rotation 总合法、状态总会变），但其它 task 一旦有"不可达 / 物理冲突"概念就必须支持。FD wrapper 已经在等下面两个信号；env 不暴露则退化成"全部成功"。

- [ ] **`info["action_failed"]: Tensor[bool]` per env** —— `_pre_physics_step` / `_get_dones` 通过 `self._step_info["action_failed"] = ...` 暴露上一步是否无效（不可达 / 不合法 / 物理冲突）。失败**不**触发 `terminated / truncated`（episode 仍在跑），只是状态没推进。FD `_rollout_random_paths` 已把它 OR 进 `ever_invalid` → `valid=False` → metric 剔除。
- [ ] **失败时不更新渲染 buffer** —— `action_failed=True` 时，env 的 `_get_observations` / 相机渲染**不**应返回新图，否则 FD candidate 渲染会出现"换汤不换药"的图、干扰 MCQ。当前是约定，未来可在 `BaseSpatialEnv` 自动 short-circuit。

## 后续扩展（可选）

- [ ] `inverse_mc.py` —— 给 initial + final 反推 action（同样基于 `BaseTaskGraph`）
- [ ] `forward_freeform.py` —— 让 VLM 直接生成下一帧描述 / caption，绕开 MC
