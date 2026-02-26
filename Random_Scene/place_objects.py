import math
import random
import numpy as np
from .clevr_config import (
    MIN_DIST,
    MARGIN,
    PLACEMENT_BOUND,
    MAX_PLACEMENT_RETRIES,
    get_radius_for_object,
)

DIRECTION_VECS = {
    "left": np.array([-1.0, 0.0, 0.0]),
    "right": np.array([1.0, 0.0, 0.0]),
    "front": np.array([0.0, -1.0, 0.0]),
    "behind": np.array([0.0, 1.0, 0.0]),
}


def place_objects(objects, seed=None):
    """
    为每个物体分配 (x, y) 地面位置，满足：
    - 中心在 [-PLACEMENT_BOUND, PLACEMENT_BOUND]^2
    - 任意两物体中心距离 >= min_dist + r_i + r_j
    - 沿 left/right/front/behind 方向，两物体投影间隔 >= margin

    objects: list of dict，每个含 shape, size, material, color；会原地添加 "position" (x, y)。
    seed: 随机种子。
    返回: 成功返回 True，失败返回 False（会重置 objects 中的 position）。
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    radii = [get_radius_for_object(obj) for obj in objects]
    positions = []  # (x, y)

    for i in range(len(objects)):
        r = radii[i]
        num_tries = 0
        while num_tries < MAX_PLACEMENT_RETRIES:
            x = random.uniform(-PLACEMENT_BOUND, PLACEMENT_BOUND)
            y = random.uniform(-PLACEMENT_BOUND, PLACEMENT_BOUND)
            dists_ok = True
            margins_ok = True
            for j, (xx, yy, rr) in enumerate(positions):
                dx, dy = x - xx, y - yy
                dist = math.sqrt(dx * dx + dy * dy)
                if dist - r - rr < MIN_DIST:
                    dists_ok = False
                    break
                for dir_name in ["left", "right", "front", "behind"]:
                    dvec = DIRECTION_VECS[dir_name]
                    margin_val = dx * dvec[0] + dy * dvec[1]
                    if 0 < margin_val < MARGIN:
                        margins_ok = False
                        break
                if not margins_ok:
                    break
            if dists_ok and margins_ok:
                positions.append((x, y, r))
                objects[i]["position"] = (x, y)
                break
            num_tries += 1
        else:
            # 放置失败，清除已填的 position
            for k in range(len(objects)):
                objects[k].pop("position", None)
            return False

    return True


def compute_relationships(scene_objects, directions=None, eps=0.2):
    """
    计算物体间空间关系（与 CLEVR scene_struct['relationships'] 一致）。
    scene_objects: list of dict，每个含 "position" (x, y) 及索引即物体 id。
    directions: 与 DIRECTION_VECS 相同格式。
    返回: dict, rel_name -> list of list; output[rel][i] = 在 rel 方向上的物体 j 的索引列表。
    """
    if directions is None:
        directions = DIRECTION_VECS
    # 只考虑平面方向
    rel_names = [k for k in directions if k not in ("above", "below")]
    out = {}
    for name in rel_names:
        dvec = np.array(directions[name][:2])
        out[name] = []
        for i, o1 in enumerate(scene_objects):
            p1 = np.array(o1["position"])
            related = []
            for j, o2 in enumerate(scene_objects):
                if i == j:
                    continue
                p2 = np.array(o2["position"])
                diff = p2 - p1
                dot = float(np.dot(diff, dvec))
                if dot > eps:
                    related.append(j)
            out[name].append(sorted(related))
    return out
