# Camera Relocalization — Task Generation Pipeline

## Overview

The pipeline generates navigation tasks where an agent must move from an **init** viewpoint to match a **goal** viewpoint in an indoor scene. Task difficulty is controlled by a composite score that considers path length, visual coverage, and relevance.

```
Scene USD
  │
  ▼
[1] Walkable Grid Computation ──────────► walkable_cells.json
  │                                        (cells, adjacency, height_map, room_cells)
  ▼
[2] 3D FOV Visibility ─────────────────► per-state visibility cache W[state]
  │                                        (which cells each viewpoint can see)
  │
  ├──► [2a] Best Orientation            (pick yaw with max FOV score)
  ├──► [2b] Goal Filtering              (remove states with low FOV score)
  │
  ▼
[3] Difficulty Score Computation ───────► difficulty_scores.json
  │   (for every valid init-goal pair)     (D score, path length, turns)
  │
  ▼
[4] Runtime Sampling ──────────────────► (goal, init) pair per episode
      (filter by difficulty range,
       render goal & init images)
```

---

## [1] Walkable Grid Computation

**Script:** `scene_preprocessor/common/walkable_grid.py`
**Output:** `walkable_cells.json`

### 1.1 Room Polygon Extraction

Extract room boundaries from scene data. Each dataset has a different format:

| Dataset | Source | Format |
|---------|--------|--------|
| InteriorAgent | `rooms.json` | List of room polygons with `[x, y]` vertices |
| InternScenes | `StructureMesh/boundary_points.json` | Single floor polygon `[x, y, z]` |
| SceneSmith | `room_geometry/*.sdf` + `house.dmd.yaml` | Floor collision boxes + room frame offsets |

### 1.2 Obstacle Extraction (with Height)

Extract floor-level furniture as **axis-aligned bounding boxes (AABB)**, represented by `Obstacle(x_min, x_max, y_min, y_max, z_top)`:

| Dataset | Source | Height (`z_top`) |
|---------|--------|-------------------|
| InteriorAgent | USDA Xform + pxr mesh BBox | `translate_z + bbox_max_z × |scale_z|` |
| InternScenes | `layout.json` bbox `[cx, cy, cz, sx, sy, sz, rz]` | `cz + sz` (center + half-height) |
| SceneSmith | SDF `<box><size>` / collision OBJ `*_coacd/*.obj` / GLTF accessor | `translate_z + z_dimension` |

**Filters applied:**
- Skip structural elements: floor, wall, door, doorsill, ceiling, window, curtain (regex: `_STRUCTURAL_NAMES`)
- Skip objects not on the floor: `z_bottom > 0.15m` (wall-mounted, sitting on furniture)
- Skip tiny items: footprint area `< 0.05 m²`
- SceneSmith additional skip list (`_SCENESMITH_SKIP`): ceiling lights, wall sconces, mirrors, paintings, rugs, clocks, etc.

**AABB limitation:** Furniture is approximated as a solid rectangular block from ground to `z_top`. Hollow spaces (e.g. under a table) are treated as solid.

### 1.3 Grid Generation

- **Grid cell size:** 0.25m (configurable via `--step`)
- **Wall margin:** Room polygons shrunk inward by `_WALL_MARGIN = 0.1m` to keep camera away from walls
- **Walkability:** A cell `(ix, iy)` at world position `(ix × step, iy × step)` is walkable if:
  1. Its center is inside at least one **shrunk** room polygon
  2. Its center is inside at least one **original** room polygon (for room ID assignment)
  3. Its center is not inside any furniture obstacle AABB
- **Door bridges:** For multi-room scenes (InteriorAgent, SceneSmith), door positions are detected from the scene data. A 3×3 cross of cells is added around each door position to bridge the wall-thickness gap (~0.24m) between adjacent room polygons. Bridge cells are assigned the room IDs of the two rooms the door connects.

**Door detection per dataset:**
- InteriorAgent: `door_NNNN` Xform entries in USDA, extract XY from translate
- SceneSmith: gaps (>0.5m) between consecutive wall collision segments in room_geometry SDF files

### 1.4 Adjacency & Components

- **4-directional adjacency:** East `(+1,0)`, North `(0,+1)`, West `(-1,0)`, South `(0,-1)`
- Two adjacent cells connect only if they **share at least one room polygon** (prevents cross-wall movement)
- **Connected components** computed via BFS on adjacency; sorted by size descending. The **largest** component is used for sampling.

### 1.5 Height Map & Room Cells

- **Height map** (`height_map`): For each cell whose center falls inside a furniture AABB, store `max(z_top)` across all overlapping obstacles. Since all retained obstacles have `z_bottom ≤ 0.15m`, the obstacle volume is effectively `[0, z_top]`. Cells with no obstacle are omitted (height = 0).
- **Room cells** (`room_cells`): All cells inside room polygons — the **union** of:
  - Cells inside shrunk polygons (before obstacle removal)
  - Door bridge cells
  
  This is a **superset** of walkable cells: it includes furniture-occupied cells and door bridge cells. Used by 3D FOV to determine room boundaries (ray stops when leaving `room_cells`).

### Output Format (`walkable_cells.json`)

```json
{
  "step": 0.25,
  "cells": [[ix, iy], ...],
  "room_ids": {"ix,iy": [room_idx, ...], ...},
  "adjacency": {"ix,iy": [east, north, west, south], ...},
  "components": [[cell_idx, ...], ...],
  "height_map": {"ix,iy": z_top, ...},
  "room_cells": [[ix, iy], ...]
}
```

Coordinates are in **scene-absolute** grid indices: `world_x = ix × step`, `world_y = iy × step`.

---

## [2] 3D FOV Visibility

**Function:** `weighted_visible_cells()` in `walkable_grid.py`

Falls back to a 2D mode (rays only in horizontal plane, stop at any non-walkable cell) when `room_cells` or `height_map` are not available.

### 2.1 Ray Casting

From camera at grid position `(ix, iy)`, height `camera_height` (default 1.6m), facing yaw direction:

1. Cast **h_rays × v_rays** (default 30 × 30 = 900) rays in the FOV cone:
   - Horizontal angles: uniformly spaced from `yaw - h_fov/2` to `yaw + h_fov/2` (default 90°)
   - Vertical angles: uniformly spaced from `-v_fov/2` to `+v_fov/2` (default 90°)

2. Each ray direction (unit vector):
   ```
   dx = cos(h_angle) × cos(v_angle)
   dy = sin(h_angle) × cos(v_angle)
   dz = sin(v_angle)
   ```

3. Step along each ray with integer step counter `s = 1, 2, ..., max_range` (default 30):
   - XY position (grid units): `rx = ix + dx × s`, `ry = iy + dy × s` → grid cell `(round(rx), round(ry))`
   - Z position (metres): `rz = camera_height + dz × s × grid_step`
   - Since XY moves `s` grid cells = `s × grid_step` metres, and Z moves `dz × s × grid_step` metres, the stepping is consistent in world units.

4. At each step, check (in order):
   - **`rz ≤ 0`** → hit ground → mark cell visible, stop ray
   - **Cell not in `room_cells`** → hit wall/room boundary → stop ray (cell NOT marked visible)
   - **`height_map[cell] > 0` and `rz ≤ height_map[cell]`** → hit obstacle → mark cell visible, stop ray
   - Otherwise → ray passes through → mark cell visible, continue

5. **Near blind zone:** Cells within `skip_near` steps (default 1) of the camera are not marked visible. This prevents the camera's own cell from dominating the score.

### 2.2 Visibility Weight

For each visible cell, track:
- `ray_counts[cell]`: number of rays that reached this cell (pass-through or hit)
- `ray_dists[cell]`: closest Euclidean grid distance from camera to this cell

Final weight:

```
weight(cell) = (ray_counts[cell] / total_rays) / max(ray_dists[cell], 1.0)
```

Where `total_rays = h_rays × v_rays = 900`.

**Key behaviors:**
- Short furniture (table, 0.4m): most rays pass over → cells behind still visible
- Tall furniture (wardrobe, 2.0m > camera 1.6m): blocks nearly all rays → cells behind hidden
- Medium furniture (sofa, 0.8m): partial occlusion → reduced weight behind it
- Visible cells include **ALL room cells** (walkable + furniture-occupied + door bridges), not just walkable cells

### 2.3 FOV Score

**Per-state FOV score** = sum of all visible cell weights:

```
fov_score(state) = Σ weight(cell)   for all visible cells
```

Typical range across scenes: 1.0 – 2.9 (for best yaw per position).

### 2.4 Best Orientation (Most Informative Yaw)

For each position `(ix, iy)`, compute FOV score for all 4 yaw directions. Pick the yaw with the highest score:

```
best_yaw(ix, iy) = argmax_{yaw ∈ {0,1,2,3}} fov_score(ix, iy, yaw)
```

Ties broken randomly.

### 2.5 Goal Filtering (Omnidirectional Vis)

Goal filtering uses **omnidirectional vis** — the sum of FOV scores across all 4 yaw directions for each position:

```
omni_vis(ix, iy) = Σ fov_score(ix, iy, yaw)   for yaw ∈ {0,1,2,3}
```

This is orientation-independent: it measures how much a position can see in total (360°). Positions with `omni_vis < threshold` are excluded as goals (corners, tight spaces with poor overall visibility). The threshold is determined by visualizing rendered camera images (`visualize_vis.py`).

Note: The **orientation** of the goal is still chosen as the best yaw (max single-direction FOV score). Only the **filtering** is omnidirectional.

---

## [3] Difficulty Score Computation

**Script:** `scene_preprocessor/common/precompute_difficulty.py`
**Output:** `difficulty_scores.json` (scene-absolute coordinates)

### 3.1 State Enumeration

Valid states = `{(ix, iy, yaw)}` where:
- `(ix, iy)` is in the **largest connected component**
- **Parity constraint:** `(ix % cells_per_move, iy % cells_per_move)` matches the largest parity group. With `move_step = 0.5m` and `grid_step = 0.25m`, `cells_per_move = 2`, so only positions with matching `(ix % 2, iy % 2)` are reachable from each other.
- **Open depth ≥ 2:** At least one of the 4 yaw directions has ≥ 2 consecutive walkable cells ahead (ensures the position is not a dead end).
- `yaw ∈ {0, 1, 2, 3}` — all 4 orientations per position are separate states (East, North, West, South)

### 3.2 Pre-compute Visibility

For **every** state (all positions × all 4 yaws), compute and cache:
```
W_cache[state] = weighted_visible_cells(state)
```
This is done once; all subsequent D score computations use this cache.

### 3.3 Reverse BFS

For each valid **goal** state `(gx, gy, gyaw)`:

1. Run **reverse BFS** from goal to find all states that can reach the goal via legal actions.
2. **Reverse transitions** (who could have arrived at the current state?):
   - Reverse of `move_forward`: predecessor at `(ix - 2×dx[yaw], iy - 2×dy[yaw], yaw)`. Both intermediate and predecessor cells must pass adjacency check in the forward direction.
   - Reverse of `turn_left` (+1 mod 4): predecessor had `yaw - 1`
   - Reverse of `turn_right` (-1 mod 4): predecessor had `yaw + 1`
   - Reverse of `turnaround` (+2 mod 4): predecessor had `yaw + 2`
3. **Parent map:** `parent[state] = next_state_on_forward_path_toward_goal`
4. **Path reconstruction:** Follow parent pointers from init → ... → goal.
5. BFS guarantees shortest path. `turn_right` (1 step) is always found before `turn_left × 3` (3 steps).

### 3.4 Difficulty Score Formula

For each goal, run a capped reverse BFS (max_depth=30). For each reachable init state found by the BFS, immediately reconstruct the path and compute the D score (process each pair as soon as BFS reaches it).

For each (init, goal) pair with reconstructed path `[s_0, s_1, ..., s_T]` where `s_0 = init`, `s_T = goal`:

#### Coverage Curve (cumulative)

How much of the **goal's** visible content has been cumulatively seen along the path so far:

```
cumulative_fov = {}
for each step i = 0, 1, ..., T:
    for cell, w in W_cache[s_i]:
        cumulative_fov[cell] = max(cumulative_fov[cell], w)
    
    coverage(i) = Σ min(cumulative_fov[c], w_g) / Σ w_g
                  for all (c, w_g) in W_cache[goal]
```

Monotonically non-decreasing. Reaches 1.0 when the agent has cumulatively seen everything the goal can see.

#### Relevance Curve (per-step)

Of what the agent **currently** sees at step i, how much overlaps with the goal's view:

```
relevance(i) = Σ min(W_cache[s_i][c], w_g) / Σ W_cache[s_i][c']
               for all (c, w_g) in W_cache[goal]
               for all c' in W_cache[s_i]
```

Can go up and down. High when agent faces toward the goal area, low when facing away.

#### Weighted AUC

Apply path-length-proportional exponential decay (α = 0.5) — early steps carry more weight, but decay adapts to path length:

```
weights = [α^(0/N), α^(1/N), ..., α^(T/N)]    where N = max(T, 1)

Acov = Σ(coverage(i) × weights(i)) / Σ weights(i)
Arel = Σ(relevance(i) × weights(i)) / Σ weights(i)
```

The last step always has weight α (= 0.5), regardless of path length. This avoids the issue of absolute-step decay (`γ^i`) where long paths' later steps are effectively ignored.

#### Final D Score

```
D = L × (1 - Acov) × (1 - Arel)
```

Where `L = max(T, 1)` = number of steps (actions) from init to goal.

**Interpretation:**
- High D = long path + poor cumulative coverage + low per-step relevance → **hard task**
- Low D = short path or high FOV overlap → **easy task**
- `D = 0` when init and goal have perfect overlap (same position, different yaw that still covers same view)

### 3.5 Difficulty Levels

| Level | D Range | Description |
|-------|---------|-------------|
| 1 (Easy) | [0, 5) | Short paths, high visual overlap |
| 2 (Medium) | [5, 10) | Moderate paths, partial overlap |
| 3 (Hard) | [10, 50) | Long paths, little visual overlap |

### Output Format (`difficulty_scores.json`)

```json
{
  "config": {
    "camera_height": 1.6,
    "h_fov_deg": 90.0,
    "v_fov_deg": 90.0,
    "move_step": 0.5,
    "grid_step": 0.25,
    "min_fov_score": 0.0,
    "min_open_depth": 2,
    "max_path_len": 30,
    "use_3d_fov": true
  },
  "stats": {
    "n_positions": 87,
    "n_states": 348,
    "n_goals": 300,
    "n_pairs": 120756,
    "fov_scores": {"min": 0.0, "p25": 1.15, "p50": 1.86, "p75": 2.32, "max": 2.72},
    "d_scores": {"min": 0.0, "p50": 5.98, "max": 26.0, "count_d1": 50956, "count_d2": ..., "count_d3": ...}
  },
  "pairs": [
    {"goal": [ix, iy, yaw], "init": [ix, iy, yaw], "d": 5.2, "len": 8, "turns": 3},
    ...
  ]
}
```

All coordinates in `pairs` are **scene-absolute** grid indices. The env applies a coordinate shift when loading them.

### 3.6 Performance Optimization

The D score computation (Phase 2) is the bottleneck — 98% of total precompute time. Three optimizations applied:

**Optimization 1: Numpy visibility matrix**
- Convert `W_cache` (dict of dicts) → `(N_states, N_cells)` float32 numpy matrix
- All `min`, `max`, `sum` operations become vectorized numpy ops
- **6.4x speedup**

**Optimization 2: Pre-compute N×N relevance matrix**
- Pre-compute `rel_matrix[goal_idx][state_idx]` for ALL (goal, state) pairs in one pass:
  `rel_matrix[gi] = min(W_matrix, W_matrix[gi]).sum(axis=1) / W_sums`
- Relevance doesn't depend on the path (only on state and goal), so it's pre-computed once and looked up in O(1)
- Coverage still requires cumulative tracking along the path (cannot be pre-computed)
- **Additional 1.6x speedup**

**Optimization 3: Capped BFS (max_depth=30)**
- BFS stops expanding beyond 30 steps — states farther than 30 actions away are unreachable for task purposes
- Reduces BFS exploration (e.g. 1012 → ~339 reachable states) and total pair count (1.4M → 871K)
- **Additional 1.8x speedup**

**Combined: ~17x total speedup** (42 min → 2.4 min for the largest test scene)

| Scene | States | Pairs | Time |
|-------|--------|-------|------|
| IA-kujiale_0003 | 1012 | 871K | 113s |
| IA-kujiale_0035 | 484 | 215K | 24s |
| IS-living_6421 | 480 | 230K | 25s |
| SM-room_120 | 536 | 287K | 28s |
| All 9 test scenes | — | 1.9M | **3.8 min** |

Full dataset estimate (353 scenes): ~2.3 hr sequential, ~35 min with 4-way parallelism.

---

## [4] Runtime Sampling

**File:** `camera_relocalization_env.py` → `_reset_idx()`

### Coordinate System

- `walkable_cells.json` and `difficulty_scores.json` use **scene-absolute** grid indices.
- The env shifts all coordinates to **env-relative** by subtracting `(ox_shift, oy_shift) = round(env_origin / grid_step)` when loading.
- `_write_camera_poses()` computes world position as `env_origin + pos_idx × grid_step`.

### With Pre-computed Scores (Fast Path)

1. At env startup, load `difficulty_scores.json` and shift pair coordinates to env-relative frame.
2. On reset: filter pairs by difficulty range `[d_min, d_max]`.
3. If no exact match: pick 100 closest pairs to midpoint `(d_min + d_max) / 2`.
4. Random sample one matching pair.
5. Set goal and init positions directly (no BFS needed).
6. Render goal image (Pass 1) → set init position → render (Pass 2).

### Without Pre-computed Scores (Slow Fallback)

1. Sample random goal position → pick best yaw (max FOV score via `weighted_visible_cells`).
2. Reverse BFS from goal → find all reachable init candidates (each with their best yaw).
3. Randomly sample init → reconstruct path → compute D score via `compute_fov_difficulty()`.
4. Accept if `d_min ≤ D ≤ d_max`, otherwise retry.
5. Max retries: 5 goal attempts × 20 init attempts per goal.
6. If no valid pair found: use last sampled pair as fallback.

---

## Navigation Action Space

| ID | Action | Effect |
|----|--------|--------|
| 0 | `noop` | No movement |
| 1 | `move_forward` | Translate 0.5m (2 grid cells) in current yaw direction |
| 2 | `turn_left` | Rotate 90° counterclockwise (yaw_idx + 1 mod 4) |
| 3 | `turn_right` | Rotate 90° clockwise (yaw_idx - 1 mod 4) |
| 4 | `turnaround` | Rotate 180° (yaw_idx + 2 mod 4) |
| 5 | `submit` | Declare task complete |

**Yaw directions:** 0 = East (0°), 1 = North (90°), 2 = West (180°), 3 = South (270°)

**Movement validation:** `move_forward` is a 2-cell atomic move. Both the **intermediate** cell `(ix + dx, iy + dy)` and the **target** cell `(ix + 2dx, iy + 2dy)` must pass adjacency checks (the forward direction must be `1` in both cells' adjacency arrays). If either fails, the agent stays in place.

**Success condition:** `submit` is successful only when the agent's position AND yaw match the goal exactly.

---

## File Layout

```
scene_dir/
├── walkable_cells.json      ← [1] walkable grid + height map + room cells
├── difficulty_scores.json   ← [3] pre-computed D scores for all pairs
├── camera_reloc_test/       ← test scenario outputs
│   ├── s00_goal.png         ← goal viewpoint render
│   ├── s00_init.png         ← init viewpoint render
│   ├── s00_step00_turn_left.png  ← BFS solution step 0
│   ├── s00_step01_move_forward.png
│   ├── s00_fov.png          ← FOV overlap map (init red, goal green, overlap yellow)
│   ├── s00_curve.png        ← coverage + relevance curves
│   └── index.html           ← auto-generated viewer
└── vis_visualization/       ← Vis score threshold tuning
    ├── fov_000_score2.721.png
    ├── ...
    └── index.html
```

---
---

# 相机重定位 — 任务生成流程（中文版）

## 概述

整个流程用于生成室内导航任务：智能体从一个**初始视角 (init)** 出发，通过移动和转向，到达与**目标视角 (goal)** 一致的位置和朝向。任务难度通过一个综合评分来控制，考虑了路径长度、视觉覆盖度和相关性。

```
场景 USD 文件
  │
  ▼
[1] 可行走网格计算 ──────────────────► walkable_cells.json
  │                                     (格子、邻接关系、高度图、房间格子)
  ▼
[2] 3D 视野 (FOV) 可见性计算 ────────► 每个状态的可见性缓存 W[state]
  │                                     (每个视角能看到哪些格子)
  │
  ├──► [2a] 最佳朝向选择             (选 FOV score 最大的朝向)
  ├──► [2b] Goal 过滤                (排除 FOV score 过低的状态)
  │
  ▼
[3] 难度分数计算 ───────────────────► difficulty_scores.json
  │   (对每一对 init-goal 组合)         (D 分数、路径长度、转弯次数)
  │
  ▼
[4] 运行时采样 ─────────────────────► 每个 episode 的 (goal, init) 对
      (按难度区间过滤，
       渲染 goal 和 init 图像)
```

---

## [1] 可行走网格计算

**脚本：** `scene_preprocessor/common/walkable_grid.py`
**输出：** `walkable_cells.json`

### 1.1 房间多边形提取

从场景数据中提取房间边界。不同数据集格式不同：

| 数据集 | 数据来源 | 格式 |
|--------|---------|------|
| InteriorAgent | `rooms.json` | 房间多边形顶点列表 `[x, y]` |
| InternScenes | `StructureMesh/boundary_points.json` | 单个地板多边形 `[x, y, z]` |
| SceneSmith | `room_geometry/*.sdf` + `house.dmd.yaml` | 地板碰撞盒 + 房间坐标偏移 |

### 1.2 障碍物提取（含高度）

提取地面上的家具，表示为**轴对齐包围盒 (AABB)**：`Obstacle(x_min, x_max, y_min, y_max, z_top)`

| 数据集 | 数据来源 | 高度 (`z_top`) 计算方式 |
|--------|---------|------------------------|
| InteriorAgent | USDA Xform + pxr mesh 包围盒 | `平移z + 包围盒最大z × |缩放z|` |
| InternScenes | `layout.json` 中的 bbox `[cx,cy,cz,sx,sy,sz,rz]` | `cz + sz`（中心z + 半高度）|
| SceneSmith | SDF `<box><size>` / 碰撞 OBJ `*_coacd/*.obj` / GLTF accessor | `平移z + z尺寸` |

**过滤规则：**
- 跳过结构元素（地板、墙、门、门槛、天花板、窗户、窗帘）
- 跳过 `z_bottom > 0.15m` 的物体（挂墙的、放在其他家具上的）
- 跳过脚印面积 < 0.05 m² 的小物件
- SceneSmith 额外跳过（`_SCENESMITH_SKIP`）：吊灯、壁灯、镜子、画作、地毯、时钟等

**AABB 近似限制：** 家具被近似为从地面到 `z_top` 的实心长方体。中空空间（如桌子下方）被视为实心。

### 1.3 网格生成

- **网格大小：** 0.25m（可通过 `--step` 配置）
- **墙壁边距：** 房间多边形向内收缩 `_WALL_MARGIN = 0.1m`，避免相机贴墙
- **可行走判定：** 一个格子 `(ix, iy)` 在世界坐标 `(ix × step, iy × step)` 处可行走，当且仅当：
  1. 格子中心在**收缩后**的房间多边形内
  2. 格子中心在**原始**房间多边形内（用于分配房间 ID）
  3. 格子中心不在任何家具 AABB 内
- **门桥接格子：** 多房间场景（InteriorAgent、SceneSmith）中，检测门的位置，在门口添加 3×3 的桥接格子来连通相邻房间（房间多边形之间有约 0.24m 的墙壁厚度间隙）。桥接格子被分配所连接的两个房间的 ID。

**门检测方式：**
- InteriorAgent：USDA 中的 `door_NNNN` Xform 条目，提取平移坐标
- SceneSmith：room_geometry SDF 中连续墙壁碰撞段之间的间隙（> 0.5m）

### 1.4 邻接关系与连通分量

- **4 方向邻接：** 东 `(+1,0)`、北 `(0,+1)`、西 `(-1,0)`、南 `(0,-1)`
- 两个相邻格子只有**共享至少一个房间多边形**时才连通（防止穿墙移动）
- 通过 BFS 计算**连通分量**，按大小降序排列。采样时使用**最大**连通分量。

### 1.5 高度图与房间格子

- **高度图 (height_map)：** 每个格子中心落在家具 AABB 内时，存储所有重叠障碍物中最高的 `max(z_top)`。由于所有保留的障碍物都满足 `z_bottom ≤ 0.15m`，障碍物体积实际上就是 `[0, z_top]`。无障碍物的格子不存储（高度为 0）。
- **房间格子 (room_cells)：** 所有在房间范围内的格子——以下的**并集**：
  - 收缩后多边形内的格子（障碍物移除前的）
  - 门桥接格子
  
  这是可行走格子的**超集**：包含家具占据的格子和门桥接格子。3D FOV 用它来判断房间边界（射线离开 `room_cells` 就停止）。

---

## [2] 3D 视野 (FOV) 可见性计算

**函数：** `walkable_grid.py` 中的 `weighted_visible_cells()`

当 `room_cells` 或 `height_map` 不可用时，回退到 2D 模式（水平射线，碰到非 walkable 格子就停）。

### 2.1 射线投射

从相机位置 `(ix, iy)`、高度 `camera_height`（默认 1.6m），朝某个方向：

1. 在 FOV 锥体内发射 **h_rays × v_rays**（默认 30 × 30 = 900）条 3D 射线：
   - 水平角度：从 `yaw - h_fov/2` 到 `yaw + h_fov/2` 均匀分布（默认 90°）
   - 垂直角度：从 `-v_fov/2` 到 `+v_fov/2` 均匀分布（默认 90°）

2. 每条射线的方向（单位向量）：
   ```
   dx = cos(水平角) × cos(垂直角)
   dy = sin(水平角) × cos(垂直角)
   dz = sin(垂直角)
   ```

3. 沿射线步进，步数 `s = 1, 2, ..., max_range`（默认 30）：
   - XY 位置（格子单位）：`rx = ix + dx × s`，`ry = iy + dy × s` → 格子 `(round(rx), round(ry))`
   - Z 位置（米）：`rz = camera_height + dz × s × grid_step`
   - 单位一致性：XY 移动 `s` 个格子 = `s × grid_step` 米，Z 移动 `dz × s × grid_step` 米

4. 每步按以下顺序检查：
   - **`rz ≤ 0`** → 撞到地面 → 标记格子可见，停止
   - **格子不在 `room_cells`** → 超出房间边界（墙壁）→ 停止（**不**标记可见）
   - **`height_map[格子] > 0` 且 `rz ≤ height_map[格子]`** → 撞到障碍物 → 标记格子可见，停止
   - 否则 → 射线穿过 → 标记格子可见，继续

5. **近距离盲区：** 距离相机 `skip_near` 步（默认 1）以内的格子不标记可见。防止相机自身所在格子主导分数。

### 2.2 可见性权重

每个可见格子追踪：
- `ray_counts[格子]`：到达该格子的射线数（穿过或撞到）
- `ray_dists[格子]`：相机到该格子的最近欧氏网格距离

最终权重：

```
weight(格子) = (ray_counts[格子] / 总射线数) / max(ray_dists[格子], 1.0)
```

总射线数 = h_rays × v_rays = 900。

**关键行为：**
- 矮家具（桌子，0.4m）：大部分射线从上方穿过 → 后面的格子仍可见
- 高家具（衣柜，2.0m > 相机 1.6m）：阻挡几乎所有射线 → 后面不可见
- 中等家具（沙发，0.8m）：部分遮挡 → 后面权重降低
- 可见格子包含**所有房间内格子**（可行走的 + 被家具占据的 + 门桥接格子），不仅仅是可行走格子

### 2.3 FOV 分数

**每个状态的 FOV 分数** = 所有可见格子权重之和：

```
fov_score(state) = Σ weight(格子)   对所有可见格子
```

Best yaw 的典型范围：1.0 – 2.9。

### 2.4 最佳朝向选择（最具信息量的朝向）

对每个位置 `(ix, iy)`，计算 4 个朝向的 FOV 分数，选 FOV 分数最高的：

```
best_yaw(ix, iy) = argmax_{yaw ∈ {0,1,2,3}} fov_score(ix, iy, yaw)
```

多个朝向分数相同时随机选一个。

### 2.5 Goal 过滤（全向 Vis）

Goal 过滤使用**全向 vis** —— 每个位置 4 个朝向的 FOV 分数之和：

```
omni_vis(ix, iy) = Σ fov_score(ix, iy, yaw)   对 yaw ∈ {0,1,2,3}
```

这是朝向无关的：衡量一个位置总共能看到多少内容（360°）。`omni_vis < 阈值` 的位置不能作为 goal（角落、狭小空间等整体可见性差的位置）。阈值通过可视化渲染图像来确定（`visualize_vis.py`）。

注意：goal 的**朝向**仍然选 best yaw（单方向 FOV 分数最高的朝向）。只有**筛选**是全向的。

---

## [3] 难度分数计算

**脚本：** `scene_preprocessor/common/precompute_difficulty.py`
**输出：** `difficulty_scores.json`（场景绝对坐标）

### 3.1 状态枚举

有效状态 = `{(ix, iy, yaw)}`，其中：
- `(ix, iy)` 在**最大连通分量**内
- **奇偶约束：** `(ix % cells_per_move, iy % cells_per_move)` 属于最大奇偶分组。`move_step = 0.5m`、`grid_step = 0.25m` 时，`cells_per_move = 2`，只有 `(ix % 2, iy % 2)` 匹配的位置才能互相到达。
- **前方深度 ≥ 2：** 至少一个朝向有 ≥ 2 个连续可行走格子（排除死胡同）
- **路径长度上限：** BFS 路径超过 30 步的 pair 被跳过（超长路径对 agent 不现实）
- `yaw ∈ {0, 1, 2, 3}` — 每个位置的 4 个朝向都作为独立状态（东、北、西、南）

### 3.2 预计算可见性

对**每个**状态（所有位置 × 所有 4 个朝向），计算并缓存：
```
W_cache[state] = weighted_visible_cells(state)
```
只计算一次，后续所有 D score 计算都直接查表。

### 3.3 反向 BFS

对每个有效的 **goal** 状态 `(gx, gy, gyaw)`：

1. 从 goal 出发运行**反向 BFS**，找到所有能通过合法动作到达 goal 的状态。
2. **反向转换规则**（谁能到达当前状态？）：
   - `move_forward` 的反向：前驱在 `(ix - 2×dx[yaw], iy - 2×dy[yaw], yaw)`。中间格子和前驱格子都必须通过正向的邻接检查。
   - `turn_left`（+1 mod 4）的反向：前驱的 `yaw` 为 `yaw - 1`
   - `turn_right`（-1 mod 4）的反向：前驱的 `yaw` 为 `yaw + 1`
   - `turnaround`（+2 mod 4）的反向：前驱的 `yaw` 为 `yaw + 2`
3. **父指针：** `parent[state] = 正向路径上的下一个状态`
4. 路径重建：从 init 沿父指针追踪到 goal
5. BFS 保证最短路径。`turn_right`（1 步）总是比 `turn_left × 3`（3 步）先被找到。

### 3.4 难度分数公式

对每个 goal，运行有界反向 BFS (max_depth=30)。BFS 每到达一个可达的 init state，立即重建路径并计算 D score（得到一个算一个）。

对每个 (init, goal) 对，重建路径 `[s_0, s_1, ..., s_T]`，其中 `s_0 = init`，`s_T = goal`：

#### 覆盖度曲线 (Coverage Curve)（累积）

沿路径**累积**看到了 goal 视野中多少内容：

```
cumulative_fov = {}
对于每一步 i = 0, 1, ..., T：
    对于 W_cache[s_i] 中的每个 (格子, w)：
        cumulative_fov[格子] = max(cumulative_fov[格子], w)
    
    coverage(i) = Σ min(cumulative_fov[c], w_g) / Σ w_g
                  对所有 (c, w_g) ∈ W_cache[goal]
```

单调不递减。当智能体累积看到了 goal 能看到的所有内容时达到 1.0。

#### 相关性曲线 (Relevance Curve)（逐步）

当前视野中有多少与 goal 视野重叠：

```
relevance(i) = Σ min(W_cache[s_i][c], w_g) / Σ W_cache[s_i][c']
               对所有 (c, w_g) ∈ W_cache[goal]
               对所有 c' ∈ W_cache[s_i]
```

可上可下。面向 goal 区域时高，背对时低。

#### 加权 AUC

使用路径比例指数衰减（α = 0.5）——前面的步骤权重更高，但衰减自动适配路径长度：

```
weights = [α^(0/N), α^(1/N), ..., α^(T/N)]    其中 N = max(T, 1)

Acov = Σ(coverage(i) × weights(i)) / Σ weights(i)
Arel = Σ(relevance(i) × weights(i)) / Σ weights(i)
```

最后一步的权重始终为 α（= 0.5），不受路径长度影响。避免了绝对步数衰减（`γ^i`）中长路径后半段被忽略的问题。

#### 最终 D 分数

```
D = L × (1 - Acov) × (1 - Arel)
```

其中 `L = max(T, 1)` = 从 init 到 goal 的步数（动作数）。

**解释：**
- D 高 = 路径长 + 累积覆盖度低 + 每步相关性低 → **困难任务**
- D 低 = 路径短 或 FOV 重叠高 → **简单任务**
- `D = 0` 当 init 和 goal 完美重叠时

### 3.5 难度等级

| 等级 | D 范围 | 描述 |
|------|--------|------|
| 1（简单） | [0, 5) | 短路径，高视觉重叠 |
| 2（中等） | [5, 10) | 中等路径，部分重叠 |
| 3（困难） | [10, 50) | 长路径，几乎无视觉重叠 |

### 3.6 性能优化

D score 计算（Phase 2）是瓶颈——占预计算总时间的 98%。三项优化：

**优化 1：Numpy 可见性矩阵**
- 将 `W_cache`（dict 嵌套 dict）转换为 `(N_states, N_cells)` 的 float32 numpy 矩阵
- 所有 `min`、`max`、`sum` 操作变为向量化 numpy 操作
- **6.4 倍加速**

**优化 2：预计算 N×N relevance 矩阵**
- 一次性预算所有 (goal, state) pair 的 relevance：
  `rel_matrix[gi] = min(W_matrix, W_matrix[gi]).sum(axis=1) / W_sums`
- Relevance 不依赖于路径（只取决于 state 和 goal），预算后 O(1) 查表
- Coverage 仍需沿路径累积追踪（无法预算）
- **额外 1.6 倍加速**

**优化 3：有界 BFS (max_depth=30)**
- BFS 不超过 30 步就不再展开——超过 30 步的状态对任务来说不现实
- 减少 BFS 探索量（如 1012 → ~339 可达状态）和 pair 总数（144万 → 87万）
- **额外 1.8 倍加速**

**综合加速：约 17 倍**（最大测试场景从 42 分钟 → 2.4 分钟）

| 场景 | States | Pairs | 耗时 |
|------|--------|-------|------|
| IA-kujiale_0003 | 1012 | 871K | 113s |
| IA-kujiale_0035 | 484 | 215K | 24s |
| IS-living_6421 | 480 | 230K | 25s |
| SM-room_120 | 536 | 287K | 28s |
| 全部 9 个测试场景 | — | 1.9M | **3.8 分钟** |

全量数据集估算（353 个场景）：顺序约 2.3 小时，4 路并行约 35 分钟。

---

## [4] 运行时采样

**文件：** `camera_relocalization_env.py` → `_reset_idx()`

### 坐标系

- `walkable_cells.json` 和 `difficulty_scores.json` 使用**场景绝对**网格索引。
- Env 加载时将所有坐标减去 `(ox_shift, oy_shift) = round(env_origin / grid_step)` 转换为**env 相对**坐标。
- `_write_camera_poses()` 计算世界位置为 `env_origin + pos_idx × grid_step`。

### 有预计算数据（快速路径）

1. 启动时加载 `difficulty_scores.json`，将 pair 坐标转换为 env 相对坐标。
2. 重置时：按难度区间 `[d_min, d_max]` 过滤 pairs。
3. 无精确匹配时：选最接近中位数 `(d_min + d_max) / 2` 的 100 个 pair。
4. 随机采样一个 pair。
5. 直接设置 goal 和 init 位置（不需要 BFS）。
6. 渲染 goal 图像（Pass 1）→ 设置 init 位置 → 渲染（Pass 2）。

### 无预计算数据（慢速回退）

1. 随机采样 goal 位置 → 选最佳朝向（最大 FOV score）
2. 从 goal 反向 BFS → 收集所有可达的 init 候选（每个用其最佳朝向）
3. 随机采样 init → 重建路径 → 通过 `compute_fov_difficulty()` 计算 D 分数
4. 如果 `d_min ≤ D ≤ d_max` 则接受，否则重试
5. 最多重试：5 次 goal × 20 次 init
6. 全部失败时：使用最后采样的 pair 作为 fallback

---

## 导航动作空间

| ID | 动作 | 效果 |
|----|------|------|
| 0 | `noop` | 不动 |
| 1 | `move_forward` | 向当前方向移动 0.5m（2 个网格格子） |
| 2 | `turn_left` | 逆时针旋转 90°（yaw_idx + 1 mod 4） |
| 3 | `turn_right` | 顺时针旋转 90°（yaw_idx - 1 mod 4） |
| 4 | `turnaround` | 旋转 180°（yaw_idx + 2 mod 4） |
| 5 | `submit` | 宣布任务完成 |

**朝向方向：** 0 = 东 (0°)、1 = 北 (90°)、2 = 西 (180°)、3 = 南 (270°)

**移动验证：** `move_forward` 是 2 格原子移动。**中间格子** `(ix + dx, iy + dy)` 和**目标格子** `(ix + 2dx, iy + 2dy)` 都必须通过邻接检查（两个格子在前进方向上的邻接值都必须为 1）。任一失败则智能体原地不动。

**成功条件：** `submit` 仅当智能体的位置**和**朝向都与 goal 完全一致时成功。

---

## 文件结构

```
scene_dir/
├── walkable_cells.json      ← [1] 可行走网格 + 高度图 + 房间格子
├── difficulty_scores.json   ← [3] 预计算的所有 pair 的 D 分数
├── camera_reloc_test/       ← 测试场景输出
│   ├── s00_goal.png         ← goal 视角渲染
│   ├── s00_init.png         ← init 视角渲染
│   ├── s00_step00_turn_left.png  ← BFS 解法第 0 步
│   ├── s00_step01_move_forward.png
│   ├── s00_fov.png          ← FOV 重叠图（init 红色，goal 绿色，重叠黄色）
│   ├── s00_curve.png        ← 覆盖度 + 相关性曲线
│   └── index.html           ← 自动生成的查看器
└── vis_visualization/       ← Vis score 阈值调参
    ├── fov_000_score2.721.png
    ├── ...
    └── index.html
```
