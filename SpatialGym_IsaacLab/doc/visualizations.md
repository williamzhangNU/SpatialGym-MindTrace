# 示例样本 — 任务跑通后放一份示例

> 任务跑通后在 `doc/visualizations/<topic>/` 放 1-2 个示例，并在原 todo 行后追加 `→ visualizations/<topic>/`。Reviewer 不跑命令就能看效果。

## 约定

- 位置：`doc/visualizations/<topic>/`（`<topic>` 用任务关键词，如 `figural-pack/`、`mental-rotation/`、`spatial-relation-redesign/`）
- 量：1-2 个 representative example，不堆量
- 命名：snake_case 短描述 + `.png` / `.md` / `.json`
- Random-agent run：跑 `python scripts/analyze.py report <run_dir>` 把生成的 `report.md` 直接拷过来
- 只放产物（图 / md / json），不放生成代码

## Assets

| Owner | Topic | 内容 |
|---|---|---|
| @zhuangzhe | `figural-pack/` | 每子目录 1 张 USD 缩略 + 该子目录 `manifest.json` 头 10 行（HF upload 前的 sanity check 一并覆盖） |
| @zhuangzhe | `random-blocks-material/` | 同 seed 旧 vs 新材质对比图（1 张拼接）+ 4 张不同 difficulty sample |
| @zhuangzhe | `generators/` | `clevr` / `random_blocks` / `spatial_relation` 各 1 张 sample + manifest 摘录 |
| @jingwen | `cr-preprocess/` | 1 张 `walkable_grid.png`、1 个完整 manifest entry JSON，**外加 1-2 个 scene 的样本**：从 manifest 取 init / goal pose 的渲染图 + 该 entry 的 `fov_iou` / `bfs_distance` 数值 |

## Tasks — 每个 task 都要

固定三样：
- 1 份 `analyze.py report` 生成的 random-agent run md（K=2 × B=2 即可）
- 1 张 success episode 的最终图
- 1 张 failure / 截断 episode 的最终图

| Owner | Task 目录 | 额外内容 |
|---|---|---|
| @zhuangzhe | `mental-rotation/` | reachable-map 可视化（每距离层一张球面散点 / axis-angle 投影）+ 1 条 bfs path 复现示例 |
| @zhuangzhe | `perspective-taking/` | 1 张 azimuth 循环 + elevation 边界示意（前后 step image 拼接） |
| @pingyue | `active-closure/` | reveal 单调性的 3 张连续 step 拼图（visibility 从低到高） |
| @jingwen | `camera-relocalization/` | start / goal pose overlay 到 `walkable_grid.png` + 1 段成功 trajectory image series |

## Pending tasks

| Owner | Topic | 内容 |
|---|---|---|
| @zhuangzhe | `spatial-relation-redesign/` | `design.md`（方向选择 + 理由 + action vocab 草表）+ 2-3 张 goal layout 示例图 |
| @zhuangzhe | `mental-folding/` | design doc + env 跑通后 1 张展开图 → 折叠示例 |
| @jingwen | `novel-path-discovery/` | env 主体写完后 1 张 scene + agent + goal 概览 + 1 段 random-agent run |

## FD-MC — 每位 task owner

跑完 [dynamics/debugging-recipes.md](dynamics/debugging-recipes.md) recipe #1 / #3 / #10 / #11 后，在 `fd-<task-fullname>/` 放：
- recipe #1 的 `summary.json` 摘录
- recipe #3 的 `per_env_metrics.jsonl` 中 1 行多步 path action 字符串
- recipe #10 的 3 个 grep 命中数
