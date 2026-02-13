"""
创建L形物体（4个相同正方体）
"""

import numpy as np
from isaacsim.core.api.objects import VisualCuboid


def create_4_L(world, cube_size=0.4, base_height=1.0, color=None):
    """
    创建L形物体（4个相同正方体）
    
    Args:
        world: World对象
        cube_size: 每个立方体的边长，默认0.4
        base_height: 基础高度，默认1.0（确保在地面上方）
        color: 立方体颜色，默认亮蓝色 [0, 200, 255]
    
    Returns:
        list: 包含4个立方体对象的列表
    """
    if color is None:
        color = np.array([0, 200, 255])  # 亮蓝色
    
    l_shape_cubes = []
    cube_positions = [
        np.array([-cube_size, 0, base_height]),  # 底部左
        np.array([0, 0, base_height]),            # 底部右
        np.array([0, 0, base_height + cube_size]),      # 右侧上1
        np.array([0, 0, base_height + 2*cube_size]),    # 右侧上2
    ]
    
    for i, pos in enumerate(cube_positions):
        cube = world.scene.add(
            VisualCuboid(
                prim_path=f"/World/L_shape_cube_{i}",
                name=f"l_cube_{i}",
                position=pos,
                size=cube_size,
                color=color,
            )
        )
        l_shape_cubes.append(cube)
    
    return l_shape_cubes


def create_xyz_axes(world, axis_length=1.0, axis_radius=0.05, base_height=1.0, origin=None):
    """
    创建xyz轴可视化

    Args:
        world: World对象
        axis_length: 轴的长度，默认1.0
        axis_radius: 轴的半径，默认0.05
        base_height: 未指定 origin 时使用的默认高度（z）
        origin: 可选，(x, y, z) 坐标系原点；若指定则三轴以此点为原点。None 则用 (0, 0, base_height)

    Returns:
        tuple: (x_axis, y_axis, z_axis) 三个轴对象
    """
    if origin is None:
        origin = np.array([0.0, 0.0, base_height], dtype=np.float64)
    else:
        origin = np.asarray(origin, dtype=np.float64)
    x_axis = world.scene.add(
        VisualCuboid(
            prim_path="/World/x_axis",
            name="x_axis",
            position=origin + np.array([axis_length / 2, 0, 0]),
            size=1.0,
            scale=np.array([axis_length, axis_radius, axis_radius]),
            color=np.array([255, 0, 0]),  # 红色
        )
    )
    y_axis = world.scene.add(
        VisualCuboid(
            prim_path="/World/y_axis",
            name="y_axis",
            position=origin + np.array([0, axis_length / 2, 0]),
            size=1.0,
            scale=np.array([axis_radius, axis_length, axis_radius]),
            color=np.array([0, 255, 0]),  # 绿色
        )
    )
    z_axis = world.scene.add(
        VisualCuboid(
            prim_path="/World/z_axis",
            name="z_axis",
            position=origin + np.array([0, 0, axis_length / 2]),
            size=1.0,
            scale=np.array([axis_radius, axis_radius, axis_length]),
            color=np.array([0, 0, 255]),  # 蓝色
        )
    )
    return x_axis, y_axis, z_axis
