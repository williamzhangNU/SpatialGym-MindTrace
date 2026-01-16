"""
Mental Rotation Task
创建一个L形物体（4个相同正方体），添加xyz轴，可以通过action旋转，并保存旋转前后的图片
使用standalone模式
"""

import os
import sys
import numpy as np
import carb.settings
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.replicator.core as rep
from isaacsim.core.api import World
from PIL import Image

# 添加当前目录到路径，以便导入自定义模块
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 导入自定义模块
from create_objects.four_L import create_4_L, create_xyz_axes
from rotation_utils import rotate_objects

# 创建世界
print("创建世界...")
my_world = World(stage_units_in_meters=1.0)
my_world.scene.add_default_ground_plane()
my_world.reset()

# 创建L形物体和xyz轴
print("创建L形物体和xyz轴...")
base_height = 1.0
l_shape_cubes = create_4_L(my_world, cube_size=0.4, base_height=base_height)
x_axis, y_axis, z_axis = create_xyz_axes(my_world, base_height=base_height)

# 等待场景加载
print("等待场景加载...")
for i in range(100):
    my_world.step(render=False)
    simulation_app.update()

# 设置replicator
print("设置replicator...")
carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

# 创建相机
print("创建相机...")
cam = rep.create.camera(position=(5, 5, 5), look_at=(0, 0, base_height))
rp = rep.create.render_product(cam, (512, 512))

# 初始化replicator
print("初始化replicator...")
rep.orchestrator.preview()

# 获取RGB annotator
print("获取RGB annotator...")
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach(rp)

# 创建输出目录
output_dir = os.path.join(os.getcwd(), "mental_rotation_output")
os.makedirs(output_dir, exist_ok=True)

# 渲染并保存旋转前的图片
print("渲染旋转前的场景...")
for i in range(50):
    my_world.step(render=False)
    simulation_app.update()

rep.orchestrator.step(rt_subframes=4)
rgb_data = rgb_annot.get_data()
img_before = Image.fromarray(rgb_data if isinstance(rgb_data, np.ndarray) else rgb_data.cpu().numpy() if hasattr(rgb_data, 'cpu') else rgb_data)
img_before.save(os.path.join(output_dir, "before_rotation.png"))
print(f"已保存旋转前的图片: {os.path.join(output_dir, 'before_rotation.png')}")

# 执行旋转
print("执行旋转：绕Y轴旋转90度")
rotate_objects(l_shape_cubes, axis="y", angle_degrees=90)

# 等待旋转完成
print("等待旋转完成...")
for i in range(50):
    my_world.step(render=False)
    simulation_app.update()

# 渲染并保存旋转后的图片
print("渲染旋转后的场景...")
rep.orchestrator.step(rt_subframes=4)
rgb_data = rgb_annot.get_data()
img_after = Image.fromarray(rgb_data if isinstance(rgb_data, np.ndarray) else rgb_data.cpu().numpy() if hasattr(rgb_data, 'cpu') else rgb_data)
img_after.save(os.path.join(output_dir, "after_rotation.png"))
print(f"已保存旋转后的图片: {os.path.join(output_dir, 'after_rotation.png')}")

print("\nMental Rotation任务完成！")
print(f"图片保存在: {output_dir}")

rep.orchestrator.wait_until_complete()
simulation_app.close()
