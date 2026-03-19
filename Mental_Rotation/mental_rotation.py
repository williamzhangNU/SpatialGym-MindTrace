import os
import sys
import argparse
import json
import numpy as np
import carb.settings
import random
from isaacsim import SimulationApp
from datetime import datetime

def _parse_args():
    parser = argparse.ArgumentParser(description="SpatialGym Mental Rotation task")
    parser.add_argument(
        "--mode",
        dest="object_mode",
        default="objaverse_plus",
        choices=["four_L", "random_shape", "objaverse_plus", "isaac_asset"],
        help="选择物体生成模式",
    )
    parser.add_argument(
        "--seed",
        dest="random_seed",
        type=int,
        default=412,
        help="random_shape 模式的随机种子",
    )
    parser.add_argument(
        "--objaverse_usd_path",
        dest="objaverse_plus_usd_path",
        default=None,
        help="objaverse_plus 模式下的本地 USD 路径；不传则随机下载/转换/加载",
    )
    parser.add_argument(
        "--isaac_asset_name",
        dest="isaac_asset_name",
        default="variant",
        help="isaac_asset 模式下的内置物体名（如 rocket/variant）",
    )
    parser.add_argument(
        "--headless",
        dest="headless",
        action="store_true",
        default=True,
        help="是否 headless 运行（默认开启）",
    )
    parser.add_argument(
        "--no-headless",
        dest="headless",
        action="store_false",
        help="关闭 headless，打开 GUI",
    )
    parser.add_argument(
        "--difficulty",
        default=None,
        type=int,
        choices=[1, 2, 3],
        help="难度等级，1: 简单，2: 中等，3: 困难。",
    )
    parser.add_argument(
        "--rotation_axis",
        default="z",
        choices=["x", "y", "z"],
        help="旋转轴，x: x轴，y: y轴，z: z轴。",
    )
    parser.add_argument(
        "--rotation_angle",
        default=90,
        type=int,
        help="旋转角度，单位：度。",
    )
    parser.add_argument(
        "--random_rotation",
        action="store_true",
        help="是否随机旋转，默认否。",
    )
    return parser.parse_args()


ARGS = _parse_args()

simulation_app = SimulationApp({"headless": ARGS.headless})

import omni.replicator.core as rep
from isaacsim.core.api import World
from PIL import Image

# ---------- 可配置参数（来自命令行） ----------
OBJECT_MODE = ARGS.object_mode
RANDOM_SEED = ARGS.random_seed
OBJAVERSE_PLUS_USD_PATH = ARGS.objaverse_plus_usd_path
ISAAC_ASSET_NAME = ARGS.isaac_asset_name

# 添加当前目录到路径，以便导入自定义模块
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 导入自定义模块
from create_objects.four_L import create_4_L, create_xyz_axes
from create_objects.random_shape import create_random_shape
from create_objects.objaverse_plus import create_one_objaverse_object
from create_objects.isaac_asset import create_one_isaac_asset
from rotation_utils import rotate_objects, get_rotation_center

# 创建世界
print("创建世界...")
my_world = World(stage_units_in_meters=1.0)
my_world.scene.add_default_ground_plane()
my_world.reset()

# 根据参数创建物体和 xyz 轴
base_height = 1.0
# 创建输出目录
time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join("/home/user/isaacsim/SpatialGym/mental_rotation_output", f"{time_str}_{OBJECT_MODE}_seed{RANDOM_SEED}")
os.makedirs(output_dir, exist_ok=True)
metadata={"mode": OBJECT_MODE, "seed": RANDOM_SEED}
if OBJECT_MODE == "four_L":
    print("创建 L 形物体和 xyz 轴...")
    object = create_4_L(my_world, cube_size=0.4, base_height=base_height)
elif OBJECT_MODE == "random_shape":
    difficulty = None
    if ARGS.difficulty:
        difficulty = ARGS.difficulty
    print(f"创建随机物体（seed={RANDOM_SEED}）和 xyz 轴...（难度：{difficulty}）")
    random_shape_xform, n_cubes, rotation_center = create_random_shape(
        my_world,
        seed=RANDOM_SEED,
        cube_size=0.5,
        base_height=base_height,
        difficulty=difficulty,
    )
    # 后续旋转统一对这个 Xform 进行
    object = [random_shape_xform]
    print(f"  生成了 {n_cubes} 个方块")
    metadata["difficulty"] = difficulty
elif OBJECT_MODE == "objaverse_plus":
    print(f"创建 Objaverse++ 物体（单个，seed={RANDOM_SEED}）和 xyz 轴...")
    object, asset_path = create_one_objaverse_object(
        my_world,
        usd_path=OBJAVERSE_PLUS_USD_PATH,
        base_height=base_height,
        seed=RANDOM_SEED,
    )
    if OBJAVERSE_PLUS_USD_PATH is None:
        print(f"  已随机加载 1 个 Objaverse++ 物体（seed={RANDOM_SEED}，可复现）")
    else:
        print(f"  已加载 1 个 Objaverse++ 物体: {OBJAVERSE_PLUS_USD_PATH}")
    metadata["asset_path"] = asset_path
elif OBJECT_MODE == "isaac_asset":
    print(f"创建 Isaac Sim 自带物体（{ISAAC_ASSET_NAME}）和 xyz 轴...")
    object = create_one_isaac_asset(
        my_world,
        asset_name=ISAAC_ASSET_NAME,
        base_height=base_height,
    )
    print(f"  已加载 1 个内置物体: {ISAAC_ASSET_NAME}")
else:
    raise ValueError(
        f"未知 OBJECT_MODE: {OBJECT_MODE}，应为 'four_L'、'random_shape'、'objaverse_plus' 或 'isaac_asset'"
    )
# 坐标系原点设在与旋转中心一致：
# - random_shape：create_random_shape 已经返回 rotation_center
# - 其他模式：沿用原来的 get_rotation_center 逻辑
if OBJECT_MODE != "random_shape":
    rotation_center = get_rotation_center(object, RANDOM_SEED)
print(f"旋转中心: {rotation_center}")
metadata["rotation_center"] = rotation_center.tolist()
x_axis, y_axis, z_axis = create_xyz_axes(
    my_world, axis_length=2.0, axis_radius=0.05, base_height=base_height, origin=rotation_center
)

# 等待场景加载（引用 USD 的物体需多等几帧才能完成加载并显示）
print("等待场景加载...")
wait_steps = 200 if OBJECT_MODE in ("isaac_asset", "objaverse_plus") else 100
for i in range(wait_steps):
    my_world.step(render=False)
    simulation_app.update()

# 设置replicator
print("设置replicator...")
carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

# 创建相机
print("创建相机...")
cam = rep.create.camera(position=(4, 4, 4), look_at=tuple(rotation_center))
rp = rep.create.render_product(cam, (512, 512))

# 创建多个光源以改善场景照明
print("创建光源...")
# 主光源（从相机方向，强度较高）
main_light = rep.create.light(
    position=(4, 4, 4),
    intensity=500,
    color=(1.0, 1.0, 1.0)
)

# 填充光源（从左侧，强度中等，提供柔和照明）
fill_light = rep.create.light(
    position=(-3, 2, 3),
    intensity=200,
    color=(1, 1, 1.0)
)

# 背光源（从后方，强度较低，增加轮廓）
back_light = rep.create.light(
    position=(-2, -2, 2),
    intensity=200,
    color=(1, 1, 1)
)

# 顶部光源（从上方，提供整体照明）
top_light = rep.create.light(
    position=(0, 0, 5),
    intensity=200,
    color=(1.0, 1.0, 1.0)
)

# 右侧补充光源
right_light = rep.create.light(
    position=(3, -2, 3),
    intensity=200,
    color=(1.0, 1, 1)
)

# 初始化replicator
print("初始化replicator...")
rep.orchestrator.preview()

# 获取RGB annotator
print("获取RGB annotator...")
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach(rp)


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
if ARGS.random_rotation:
    axis = random.choice(["x", "y", "z"])
    angle_degrees = random.randint(0, 360)
    print(f"执行旋转：绕{axis}轴旋转{angle_degrees}度")
    rotate_objects(object, axis=axis, angle_degrees=angle_degrees, center_seed=RANDOM_SEED, rotation_center=rotation_center)
    metadata["rotation_axis"] = axis
    metadata["rotation_angle"] = angle_degrees
else:
    print(f"执行旋转：绕{ARGS.rotation_axis}轴旋转{ARGS.rotation_angle}度")
    rotate_objects(object, axis=ARGS.rotation_axis, angle_degrees=ARGS.rotation_angle, center_seed=RANDOM_SEED, rotation_center=rotation_center)
    metadata["rotation_axis"] = ARGS.rotation_axis
    metadata["rotation_angle"] = ARGS.rotation_angle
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
with open(os.path.join(output_dir, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=4)
    print(f"已保存 metadata: {os.path.join(output_dir, 'metadata.json')}")
rep.orchestrator.wait_until_complete()
simulation_app.close()
