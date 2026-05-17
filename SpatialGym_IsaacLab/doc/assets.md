# Assets — 资源 hygiene

资源下载、生成、camera-relocalization 预处理的 checklist。每节顶部标 owner。

> 默认 cwd = `SpatialGym_IsaacLab/`。下面凡是写 "outside Isaac Sim env" 的步骤，**不要**用 `spatial_gym` env（`usd-core` / `pxr` 与 `isaaclab` 的 USD 版本冲突），用一个独立的 Python env。
>
> 任务跑通后按 [visualizations.md](visualizations.md) 放一份示例。

---

## 1. Figural pack — download + HF 上传 (@zhuangzhe)

从 `spatial_gym` env 跑（或经 `bash setup_isaac.sh assets` 间接调用）：

```bash
bash SpatialGym_IsaacLab/assets/download.sh
```

HuggingFace 预编 pack 已 ship `manifest.json`，本地不需要再生成。**看哪里**：`assets/data/figural/` 下的目录结构 + 脚本 stdout。

**Download 期望**：
- [ ] 每个 archive **子目录**自带 `manifest.json`（如 `assets/data/figural/select_objects/manifest.json`、`random_shapes_usd/manifest.json` ……），不再依赖顶层聚合 manifest
- [ ] 每个 archive 子目录都存在（`random_shapes_usd/`、`select_objects/`、……）
- [ ] 每个子目录的 USD 数量 = 脚本打印的 count（没有 `0` 行）
- [ ] 逐子目录抽 1 个：`python tests/inspect_usd.py assets/data/figural/<subdir>/` 报告 plausible bbox + Z 上轴（batch 模式直接给 pass/fail 总览）
- [ ] 用任一 USD viewer（`usdview` / Isaac Sim / Blender 都可）抽看一个 —— 能看到几何即可
- [ ] 每个子目录抽 1 个截图 + manifest 头几行 → [visualizations.md](visualizations.md)

**上传 / 更新 `spatialgym/assets` 前**：
- [ ] Archive 含一份合法 `manifest.json`，与 USD 同目录
- [ ] `inspect_usd.py` 跑整个子目录全 PASS（Z-up、SI metres、`/Root` Xform、bbox 中心在原点、size 在范围内、不带 light / camera / rigid body）
- [ ] 所有 archive 都自带 manifest 后：删 `assets/download.sh` 里的 `generate_manifest`（lines 18 / 35–40），并删除 `assets/utils/generate_manifest.py`

---

## 2. Asset generation (@zhuangzhe)

**outside Isaac Sim env**（usd-core 冲突）。

| 类型 | 输出 | Smoke 命令 |
|---|---|---|
| `clevr` | `assets/data/figural/clevr_objects/` | `python assets/utils/generate_asset.py clevr -o assets/data/figural/clevr_objects -n 10 -d 1 2 3 --manifest` |
| `random_blocks` | `assets/data/figural/random_shapes/` | `python assets/utils/generate_asset.py random_blocks -o assets/data/figural/random_shapes -n 10 -d 1 --manifest` |
| `spatial_relation` | `assets/data/figural/spatial_relation/` | `python assets/utils/generate_asset.py spatial_relation -o assets/data/figural/spatial_relation -n 10` |
| `voxelize` (单文件) | `voxel.usd` | `python assets/utils/generate_asset.py voxelize --input assets/data/figural/random_shapes/<name>.usd --output voxel.usd --resolution 32` |
| `voxelize` (批量) | `voxels/` | `python assets/utils/generate_asset.py voxelize --input assets/data/figural/objaverse++/ --output assets/data/figural/objaverse++_voxels/ --workers 4` |

`voxelize` 的输入来自 §1 下载的 HF pack（`random_shapes/`、`objaverse++/`）；单文件用任一 `*.usd`，批量喂整个子目录。

**每个 generator 期望**：
- [ ] 输出 USD 能在 `usdview` 中打开，无报错
- [ ] 含 `manifest.json` 的，其中 `objects` 与 task-specific 字段齐全
- [ ] `--seed` 重跑可复现（USD 字节级一致）
- [ ] `-d` 列多 difficulty 时，`clevr` / `random_blocks` 的每 difficulty 文件数 = `floor(n / |d|)`（余数加给第一个；见 `assets/utils/generators/common.py::even_difficulties`）
- [ ] Voxel USD：`python tests/inspect_usd.py <usd-or-dir> --check-voxel` 全部 `[OK]`（支持单文件 / 整目录并行）

### Random blocks 材质改造

当前默认 cyan + 黑边 wireframe ([random_blocks.py:18-19](../assets/utils/generators/figural/random_blocks.py#L18-L19)) 看起来过于"程序生成"。换成 CLEVR 风格的自然材质 —— PBR roughness + 颜色 —— 让 random_blocks 视觉上能跟 CLEVR / objaverse++ 混采。

- [ ] 选一种**固定**材质（不要 per-shape 随机；参考 CLEVR 的某一种，如 matte 或 metal），所有 cube 用同一材质
- [ ] 保留 cube 间的可视边界：可继续用黑边 wireframe，或换更自然的方式（轻微 edge shading / 阴影间隙等），目的是让 reviewer 一眼能数出方块边
- [ ] 同 seed 旧/新对比图 → [visualizations.md](visualizations.md)

### Random blocks difficulty 设计（_optional, 低优_）

> 这一段是 mental-rotation 信号质量的再优化，不影响主流程。

block 数本身是弱信号 —— spatial-cognition 文献里 **紧凑度（compactness）** 与 **对称性** 才是主导：chain 状给 landmark "arms" 锚定朝向；compact / mirror-symmetric 把旋转线索抹掉。当前 frontier expansion 是 unbiased ⇒ d=3 (8 块) 经常比 d=1 (4 块 compact) 还简单。

- [ ] 按 distance-to-centroid 偏置 frontier 选择；逐 difficulty 拉升 compactness
- [ ] 拒绝旋转对称（24-rotation orbit 退化）样本，让每个样本有唯一 ground truth

---

## 3. Camera Relocalization — preprocess + manifest (@jingwen)

**outside Isaac Sim env**（用 `usd-core` / `pxr`）。

```bash
cd SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/
./run_preprocess.sh /path/to/test_subset --scene-workers 4
./run_preprocess.sh /path/to/test_subset --dataset-type internscenes-gen --force
```

**看哪里**：
- 每 scene 的 `walkable_cells.json` / `difficulty_scores.json` / `visibility.json` / `walkable_grid.png`
- 数据目录顶层的 `manifest.json` 与 `manifest_{interioragent,internscenes-gen,scenesmith}.json`

**期望**：
- [ ] 上述 per-scene 输出全部存在
- [ ] 每个 manifest entry 含 `id` / `usd` / `dataset_type` / `walkable_cells` / `difficulty_scores` / `difficulty_counts={d1, d2, d3}`；`visibility` 可选
- [ ] `difficulty_scores.json::pairs[*].tier ∈ {1, 2, 3}`，被 `constants.DIFFICULTY_CONSTRAINTS` 的 `(d_range, len_range)` 联合 filter 通过；不匹配任何 tier 的 pair 被 drop
- [ ] `walkable_cells.json::components` 有 ≥ 1 个连通分量；`room_cells ⊆ cells`；`step == --grid-step`
- [ ] `visibility.json::states` 与 `W_sums` 长度都 = `n_states`；`overlap` key 形如 `"i,j"` 且 `i < j`
- [ ] 混合数据集的顶层 `manifest.json` 仅供 informational —— runtime 必须用 per-dataset manifest（env 在混合 `dataset_type` 下抛错）
- [ ] `--min-d1 / --min-d2 / --min-d3` 能 drop 该 tier pair 不够的 scene；`--force` 在输出已存在时仍重跑
