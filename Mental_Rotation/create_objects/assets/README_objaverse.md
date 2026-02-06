# Objaverse++ 资产目录

将 **单个 USD 文件** 放在此目录并命名为 `objaverse_sample.usd`，即可在 Mental Rotation 任务中用 `OBJECT_MODE = "objaverse_plus"` 加载。

## 获取 Objaverse++ 模型

- **Hugging Face**: [ObjaversePlusPlus](https://huggingface.co/datasets/cindyxl/ObjaversePlusPlus) 等
- 常见格式为 **GLB**；Isaac Sim 需 **USD**。可用以下方式之一转换：
  - 在 Isaac Sim 中：File → Import → 选择 GLB，再 File → Export 为 USD
  - 或使用 [Blender](https://www.blender.org/) / 其他工具将 GLB 导出为 USD

也可使用任意兼容的 `.usd` / `.usda` / `.usdc` 网格文件，不必来自 Objaverse++。

## 使用

在 `mental_rotation.py` 中设置：

```python
OBJECT_MODE = "objaverse_plus"
```

若使用其他路径或文件名，可修改脚本中的 `OBJAVERSE_PLUS_USD_PATH` 变量。
