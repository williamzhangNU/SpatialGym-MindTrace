import math
import random
import numpy as np
import torch
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats


def get_rotation_center(objects, center_seed=None):
    """与 rotate_objects 使用相同规则计算旋转中心：随机选一个物体中心（可传 center_seed 复现）。"""
    if not objects:
        return np.array([0.0, 0.0, 1.0])
    all_positions = []
    for obj in objects:
        pos, _ = obj.get_world_pose()
        pos_np = pos.cpu().numpy() if torch.is_tensor(pos) else np.array(pos)
        all_positions.append(pos_np)
    rng = random.Random(center_seed) if center_seed is not None else random
    if len(all_positions) == 1:
        return np.array(all_positions[0], dtype=np.float64)
    idx = rng.randint(0, len(all_positions) - 1)
    return np.array(all_positions[idx], dtype=np.float64)


def rotate_objects(objects, axis="x", angle_degrees=90, center_seed=None, rotation_center=None):
    """
    旋转一组物体

    Args:
        objects: 物体列表（例如立方体列表）
        axis: 旋转轴 ('x', 'y', 'z')
        angle_degrees: 旋转角度（度）
        center_seed: 可选，随机选取旋转中心时使用的种子；rotation_center 为 None 时有效。
        rotation_center: 可选，(x,y,z) 旋转中心；若传入则直接使用，与坐标系原点一致。
    """
    angle_rad = math.radians(angle_degrees)

    all_positions = []
    for obj in objects:
        pos, _ = obj.get_world_pose()
        pos_np = pos.cpu().numpy() if torch.is_tensor(pos) else np.array(pos)
        all_positions.append(pos_np)
    if rotation_center is not None:
        center = np.asarray(rotation_center, dtype=np.float64)
    else:
        center = get_rotation_center(objects, center_seed)
    
    # 创建旋转矩阵
    if axis == "x":
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        rot_matrix = np.array([
            [1, 0, 0],
            [0, cos_a, -sin_a],
            [0, sin_a, cos_a]
        ])
    elif axis == "y":
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        rot_matrix = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
    elif axis == "z":
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        rot_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
    else:
        raise ValueError(f"未知的旋转轴: {axis}，必须是 'x', 'y', 或 'z'")
    
    # 对每个物体应用旋转
    for obj in objects:
        pos, orient = obj.get_world_pose()
        pos_np = pos.cpu().numpy() if torch.is_tensor(pos) else np.array(pos)
        current_quat = orient.cpu().numpy() if torch.is_tensor(orient) else np.array(orient)
        
        # 相对于中心的位置
        rel_pos = pos_np - center
        
        # 应用旋转矩阵
        rotated_rel_pos = rot_matrix @ rel_pos
        new_pos = center + rotated_rel_pos
        
        # 旋转方向
        if axis == "x":
            rotation_euler = np.array([angle_degrees, 0, 0])
        elif axis == "y":
            rotation_euler = np.array([0, angle_degrees, 0])
        else:
            rotation_euler = np.array([0, 0, angle_degrees])
        
        rotation_quat_result = euler_angles_to_quats(rotation_euler, degrees=True)
        if isinstance(rotation_quat_result, np.ndarray):
            rotation_quat = rotation_quat_result[0] if rotation_quat_result.ndim > 1 else rotation_quat_result
        else:
            rotation_quat = np.array(rotation_quat_result)
        
        # 四元数乘法
        def quat_multiply(q1, q2):
            """四元数乘法 q1 * q2"""
            w1, x1, y1, z1 = q1
            w2, x2, y2, z2 = q2
            return np.array([
                w1*w2 - x1*x2 - y1*y2 - z1*z2,
                w1*x2 + x1*w2 + y1*z2 - z1*y2,
                w1*y2 - x1*z2 + y1*w2 + z1*x2,
                w1*z2 + x1*y2 - y1*x2 + z1*w2
            ])
        
        new_quat = quat_multiply(rotation_quat, current_quat)
        
        # 设置新位置和方向
        obj.set_world_pose(position=new_pos, orientation=new_quat)
