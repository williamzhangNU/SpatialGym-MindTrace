# SpatialGym Task TODO

## General

### Reward & Success Criteria
- [ ] Implement orientation-error-based reward (currently placeholder returning 0)
  - Compute angular distance between current and target quat at "done"
  - Reward = f(angular_error) — e.g., 1.0 if within threshold, partial credit otherwise
- [ ] Define success: terminated (agent said "done") AND angular_error < threshold
  - Update `compute_success_rate` to use orientation error, not total reward > 0

### Trajectory Logging Enhancements
- [ ] Log per-env reset state: `initial_quat`, `target_quat`, `difficulty`
- [ ] Log per-step `multiplier` alongside `parsed_action` in trajectory records
- [ ] Log `angular_error` at each step (distance from current to target)
- [ ] Log `shortest_distance` (BFS min unit steps from initial to target) at reset

### GRPO Training
- [ ] Implement `_pack_grpo_rollout` in orchestrator (currently stub)


---

## Mental Rotation

### Analysis Pipeline
- [ ] Decompose agent actions into unit steps for analysis
  - Agent outputs e.g. "+x 3" → decompose to ["+x", "+x", "+x"] (3 unit steps of 30 deg)
  - All comparisons with oracle should use unit-step counts, not raw action counts
- [ ] Compute and log oracle shortest path at reset time
  - Use `shortest_rotation_sequence(initial_quat, target_quat, step_deg)` from `rotation_utils`
  - Store both `shortest_sequence: list[str]` and `min_distance: int` (len of sequence)
- [ ] Record `current_quat` in trajectory at each step for post-hoc replay

### Metrics (per-episode)
- [ ] **Optimality ratio** = agent_total_unit_steps / oracle_min_distance
  - Measures path efficiency; 1.0 = optimal, >1.0 = suboptimal, <1.0 should not happen
- [ ] **Angular error at termination** (degrees) — how close was the agent when it stopped?
- [ ] **Done accuracy** — fraction of episodes where agent said "done" at the correct orientation
  - Separate from success_rate: tracks whether agent knows *when* to stop
- [ ] **Premature done rate** — fraction of "done" actions issued while error > threshold
- [ ] **Truncation rate** — fraction of episodes that hit max_turns without "done"

### Metrics (aggregate / diagnostic)
- [ ] **Per-axis action distribution** — histogram of +x/-x/+y/-y/+z/-z usage
  - Compare with oracle per-axis distribution to detect axis bias
- [ ] **Per-axis accuracy** — does the agent rotate the correct axis? Compare agent's first action axis vs. oracle's first action axis
- [ ] **Redundant action rate** — fraction of agent unit steps that cancel each other (e.g., +x then -x)
- [ ] **Step-wise angular error curve** — angular distance to goal over turns (should decrease monotonically for a competent agent)
- [ ] **Difficulty breakdown** — all above metrics stratified by difficulty level (1/2/3)

### Prompt & Interaction
- [ ] Evaluate whether showing axis color labels (RED=X, BLUE=Y, YELLOW=Z) actually helps
- [ ] Test multi-image vs. side-by-side composite for goal+current presentation
- [ ] Evaluate effect of chain-of-thought prompting (e.g., "first describe the difference, then act")
