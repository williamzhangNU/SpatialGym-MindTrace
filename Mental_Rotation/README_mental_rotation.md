# Mental Rotation Task

这是一个mental rotation任务的实现，目前可以创建一个L形物体（4个相同正方体），添加xyz轴，可以通过action旋转，并保存旋转前后的图片。

## 功能

1. 创建L形物体（4个相同正方体）
2. 添加xyz轴可视化（红色=X轴，绿色=Y轴，蓝色=Z轴）
3. 可以通过action旋转物体（绕x、y或z轴）
4. 保存旋转前后的渲染图片

## 运行方法


```bash
cd /home/user/isaacsim
./experiments/run_mental_rotation.sh
```


### 注意事项

- 代码默认使用 `headless=True` 模式（无GUI），适合服务器环境
- 如果需要GUI显示，可以修改代码中的 `headless=True` 为 `headless=False`
- 在headless模式下，渲染和保存图片功能完全正常，只是不显示窗口

## 输出

图片保存在：`experiments/mental_rotation_output/`
- `before_rotation.png`: 旋转前的图片
- `after_rotation.png`: 旋转后的图片

## 修改旋转参数

在代码中修改以下行来改变旋转轴和角度：

```python
rotate_l_shape(axis="y", angle_degrees=90)  # 可以改为 "x", "y", 或 "z"，角度可以任意设置
```


## camera debug
运行debug_camera.py，检查是否正常输出了图片