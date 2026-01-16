"""
简单的相机测试脚本
创建一个立方体，测试相机是否能正确渲染
使用replicator方式
"""

import os
import numpy as np
import carb.settings
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.replicator.core as rep
from isaacsim.core.api import World
from isaacsim.core.api.objects import VisualCuboid
from PIL import Image

# 创建世界
print("创建世界...")
my_world = World(stage_units_in_meters=1.0)
my_world.scene.add_default_ground_plane()
my_world.reset()

# 创建一个简单的立方体
print("创建立方体...")
cube = my_world.scene.add(
    VisualCuboid(
        prim_path="/World/test_cube",
        name="test_cube",
        position=np.array([0, 0, 1.0]),  # 放在高度1.0处，在地面上方
        size=1.0,  # 增大尺寸，边长1.0米，更容易看到
        color=np.array([255, 0, 0]),  # 红色，非常明显
    )
)

# 等待场景加载
print("等待场景加载...")
for i in range(100):
    my_world.step(render=False)
    simulation_app.update()

# 验证立方体位置
print("验证立方体位置...")
try:
    pos, orient = cube.get_world_pose()
    pos_np = pos.cpu().numpy() if hasattr(pos, 'cpu') else np.array(pos)
    print(f"立方体位置: {pos_np}")
except Exception as e:
    print(f"获取位置失败: {e}")

# 设置replicator
print("设置replicator...")
carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

# 创建相机（使用replicator方式，明确指定look_at）
print("创建相机...")
cam = rep.create.camera(position=(5, 5, 5), look_at=(0, 0, 1.0))  # 看向立方体位置
rp = rep.create.render_product(cam, (512, 512))

# 初始化replicator
print("初始化replicator...")
rep.orchestrator.preview()

# 获取RGB annotator
print("获取RGB annotator...")
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach(rp)

# 渲染场景
print("渲染场景...")
# 先运行一些物理步骤
for i in range(50):
    my_world.step(render=False)
    simulation_app.update()

# 使用replicator渲染
print("使用replicator渲染...")
rep.orchestrator.step(rt_subframes=4)

# 获取相机图像
print("获取相机图像...")
try:
    rgb_data = rgb_annot.get_data()
    print(f"RGB数据形状: {rgb_data.shape}, 类型: {type(rgb_data)}")
    
    # 转换为PIL Image
    if isinstance(rgb_data, np.ndarray):
        img = Image.fromarray(rgb_data)
    else:
        # 如果是torch tensor，转换为numpy
        img = Image.fromarray(rgb_data.cpu().numpy() if hasattr(rgb_data, 'cpu') else rgb_data)
    
    # 保存图片
    output_dir = os.path.join(os.getcwd(), "experiments", "mental_rotation_output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "debug_camera_test.png")
    img.save(output_path)
    print(f"图片已保存: {output_path}")
    
    # 检查图片是否为空
    img_array = np.array(img)
    print(f"图片信息: 形状={img_array.shape}, 最小值={img_array.min()}, 最大值={img_array.max()}, 平均值={img_array.mean()}")
    
    if np.all(img_array == 0) or img_array.max() < 10:
        print("警告: 图片几乎是全黑的，可能没有渲染到任何内容")
        print("尝试调整相机位置和物体位置...")
    else:
        print("相机渲染成功！能看到物体！")
        
except Exception as e:
    print(f"获取图像失败: {e}")
    import traceback
    traceback.print_exc()

# 等待replicator完成
rep.orchestrator.wait_until_complete()

print("测试完成")
simulation_app.close()
