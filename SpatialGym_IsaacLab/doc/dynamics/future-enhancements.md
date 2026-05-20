# Dynamics 未来增强（FD + ID，非 MVP）

> 此文件只列 **方向 + 动机**，不含实现细节。MVP / debug 验收见
> [`mr-fd-id-debug-todo.md`](mr-fd-id-debug-todo.md)、各任务的 ID 接入
> 见 [`inverse-mc-plan.md §3.2`](inverse-mc-plan.md)。

---

## 1. 多步 ID：prefix-shared / suffix-divergent 硬负样本

- [ ] **ID `PathDistractorSampler` 增加 prefix-shared 模式**

**Why.** 当前 `RandomPathDistractorSampler` 在多步（`L > 1`）下采样完全独立的
distractor path。结果：模型只要前几步对就能排除大部分干扰项，无需逐步推理。
更难的负样本应该 **前 k 步与 GT 一致、后 L−k 步发散**，强迫模型对路径每一步
都判断正确。

**How to think about it.**
- 新 sampler（暂名 `PrefixSharedPathDistractorSampler`）或现有 sampler 的开关项。
- 关键参数：分裂点 k 的分布（uniform / weighted to late-divergence / fixed k=L−1
  作为最难档）。
- 仍走 `_sample_and_rollout_with_retry` 的 `accept_fn`（不能撞 GT 终态、env 内不
  重名），只是采样空间变窄。
- MR 撞终态概率低，主要受益者是 PT / CR / AC（action 词表小）。
- 与 [`inverse-mc-plan.md §4`](inverse-mc-plan.md) 中既有的 "Hard-negative
  `PathDistractorSampler`" 是同一棵树的两片叶子，可一并设计。

---

## 2. Action 分类（categories）感知采样

- [ ] **`BaseTaskGraph` 支持 `action_categories: dict[str, str]`，`sample_action(_path)` 接受 category 约束**

**Why.** 每个 task 的 action 天然可分组：

| Task | 候选分类 |
|---|---|
| MentalRotation | `{yaw}`, `{pitch}`, `{roll}` (三轴) — `done` 走 terminal 单独 |
| PerspectiveTaking | `{az}`, `{el}` |
| CameraRelocalization | `{translation: fwd/back/left/right}`, `{rotation: turn}` |
| ActiveClosure | `{view}`, `{reveal}` |

按类别采样能解锁两个用例：

1. **更难 GT path**：`sample_action_path(..., category_constraints=...)` 接受形如
   "所有 step 同类"（单轴旋转）或"必须跨 ≥2 类"（轴切换）等约束。可用于
   curriculum 或评测 slicing（"纯 yaw" vs "混合轴" 的 success_rate）。
2. **更难 distractor**：与 §1 配合 —— 分歧点的 distractor action 选 **同类不同
   参数**（如 GT `yaw +1` → distractor `yaw -1`）比 **跨类**（`yaw → pitch`）更
   难辨。FD 单步 distractor 也受益（替换 `RandomStateDistractorSampler` 时复用
   类别信息）。

**How to think about it.**
- 默认 `action_categories = None`（不分类）→ 现有行为不变，opt-in。
- 类别定义放 task graph（已是 action 词表的 single source of truth），不渗透到
  env / cfg。
- 与 §1 的耦合点：prefix-shared sampler 的分歧步可调用类别约束 API。
- ⚠ 注意 terminal action（`done`）与 invalid action 的归类边界 —— 设计时先列
  出每个 task 的精确映射再动手。

---

## 既有方向（保留链接，避免重复）

- [`inverse-mc-plan.md §4`](inverse-mc-plan.md) — hard-negative
  `PathDistractorSampler`、`acc_len_<L>` bucket、inverse-freeform、retry 计数
  外露
- [`README.md §4`](README.md) — `forward_freeform`
