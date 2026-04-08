import random
from .clevr_config import (
    sample_scene_objects,
    SIZE_TO_RADIUS,
    COLORS_RGB,
)
from .place_objects import place_objects, compute_relationships


def build_scene(seed=None, num_objects=None, base_height=0.0):
    """
    生成一个 CLEVR 风格场景。
    - 随机采样物体属性并放置位置，直到成功。
    - base_height=0 时物体贴地摆放（底面 z=0）；物体中心 z = base_height + 半高。

    返回: scene_struct: dict，包含
        - objects: list of dict，每项含 shape, size, material, color, position (x,y), 3d_coords (x,y,z), pixel_coords 暂不填
        - relationships: 空间关系（可选）
        - directions: 方向向量（可选）
    """
    attempt = 0
    while True:
        attempt += 1
        objects = sample_scene_objects(seed=seed if attempt == 1 else None, num_objects=num_objects)
        if place_objects(objects, seed=seed if attempt == 1 else None):
            break
        if attempt > 100:
            raise RuntimeError("place_objects 多次失败")

    # 计算每个物体的 3d 坐标与几何尺寸
    for i, obj in enumerate(objects):
        x, y = obj["position"]
        r = SIZE_TO_RADIUS[obj["size"]]
        if obj["shape"] == "cube":
            # 立方体中心高度：半高 = r（若用边长 2r）
            half_h = r
        else:
            half_h = r  # sphere/cylinder 半径即半高
        z = base_height + half_h
        obj["3d_coords"] = (x, y, z)
        obj["radius"] = r

    relationships = compute_relationships(objects)
    scene_struct = {
        "objects": objects,
        "relationships": relationships,
        "directions": {
            "left": [-1.0, 0.0, 0.0],
            "right": [1.0, 0.0, 0.0],
            "front": [0.0, -1.0, 0.0],
            "behind": [0.0, 1.0, 0.0],
        },
        "base_height": base_height,
    }
    return scene_struct
