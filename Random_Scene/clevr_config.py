import random
import numpy as np

SHAPES = ["cube", "sphere", "cylinder"]

SIZE_TO_RADIUS = {
    "small": 0.25,
    "large": 0.35,
}

MATERIALS = ["rubber", "metal"]

COLORS_RGB = {
    "gray": [128, 128, 128],
    "red": [255, 80, 80],
    "blue": [80, 80, 255],
    "green": [80, 255, 80],
    "brown": [165, 100, 60],
    "purple": [180, 80, 255],
    "cyan": [80, 255, 255],
    "yellow": [255, 255, 80],
}

COLOR_NAMES = list(COLORS_RGB.keys())

MIN_OBJECTS = 3
MAX_OBJECTS = 10
MIN_DIST = 0.25
MARGIN = 0.4
# 位置范围 [-PLACEMENT_BOUND, PLACEMENT_BOUND]
PLACEMENT_BOUND = 2.5
MAX_PLACEMENT_RETRIES = 50


def sample_scene_objects(seed=None, num_objects=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    n = num_objects if num_objects is not None else random.randint(MIN_OBJECTS, MAX_OBJECTS)
    out = []
    for _ in range(n):
        out.append({
            "shape": random.choice(SHAPES),
            "size": random.choice(list(SIZE_TO_RADIUS.keys())),
            "material": random.choice(MATERIALS),
            "color": random.choice(COLOR_NAMES),
        })
    return out


def get_radius_for_object(obj):
    """物体占位半径（用于碰撞/间距）。立方体用外接球半径。"""
    r = SIZE_TO_RADIUS[obj["size"]]
    if obj["shape"] == "cube":
        # CLEVR: 立方体边长对应 r 时，外接球半径 = r * sqrt(3/2) 约等于 1.22r；这里用 r 作为“半边长”则外接球 = r*sqrt(3)
        # 为与 sphere/cylinder 的 r 一致，我们直接用 SIZE_TO_RADIUS 作为占位半径
        return r
    return r


def color_name_to_np(color_name):
    """返回 (3,) numpy array, 0-255."""
    return np.array(COLORS_RGB[color_name], dtype=np.float64)
