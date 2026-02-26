
## 运行方式

在项目根目录（SpatialGym）下，使用 Isaac Sim 的 Python 运行（每次运行只生成**一个**场景）：

```bash
# 默认：seed=42，物体数 3~10 随机，输出到 Random_Scene/render_images
python3 Random_Scene/render.py --seed 42 --out-dir Random_Scene/render_images

# 保存场景 JSON（便于后续做 VQA 或关系推理）
python3 Random_Scene/render.py --save-scenes

# 指定物体数
python3 Random_Scene/render.py --num-objects 6 --headless
```

输出目录中直接包含 `view0.png`, `view1.png`, `view2.png`；若加 `--save-scenes` 则还有 `scene.json`。运行时会打印本场景的形状与材质分布（cube/sphere/cylinder、rubber/metal），便于确认随机是否生效。
