import random
import numpy as np
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.prims import SingleXFormPrim

# 黑色边框颜色
BLACK = np.array([0, 0, 0])

# 6 个邻接方向：(dx, dy, dz)
DIRECTIONS = [
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
]


def generate_random_block_positions(seed, num_blocks_min=4, num_blocks_max=10, difficulty=None):
   
    random.seed(seed)
    np.random.seed(seed)
    if difficulty is None:
        n = random.randint(num_blocks_min, num_blocks_max)
    else:
        if difficulty == 1:
            n = 4
        elif difficulty == 2:
            n = 6
        elif difficulty == 3:
            n = 8
    occupied = {(0, 0, 0)}
    frontier = [(0, 0, 0)]

    while len(occupied) < n:
        if not frontier:
            break
        base = random.choice(frontier)
        dx, dy, dz = random.choice(DIRECTIONS)
        nx, ny, nz = base[0] + dx, base[1] + dy, base[2] + dz
        candidate = (nx, ny, nz)
        if candidate in occupied:
            continue
        occupied.add(candidate)
        frontier.append(candidate)
        if len(occupied) >= n:
            break

    return list(occupied)


def _add_cube_black_edges(
    world,
    cube_index,
    cube_center_pos,
    cube_size,
    edge_thickness=None,
    parent_prim_path="/World",
):
    """添加 12 条黑色边，放在 parent_prim_path 下，便于整体归为一个 Xform。"""
    t = edge_thickness or max(cube_size / 50.0, 0.01)
    s = cube_size
    edges = []
    j = 0
    for axis in range(3):  # 沿 X / Y / Z 的 4 条边
        scale = [t, t, t]
        scale[axis] = s
        for a in (-1, 1):
            for b in (-1, 1):
                center = [0.0, 0.0, 0.0]
                center[(axis + 1) % 3] = a * (s / 2)
                center[(axis + 2) % 3] = b * (s / 2)
                edge_prim_path = f"{parent_prim_path}/edge_cube{cube_index}_{j}"
                edge = world.scene.add(
                    VisualCuboid(
                        prim_path=edge_prim_path,
                        name=f"cube{cube_index}_edge_{j}",
                        position=cube_center_pos + np.array(center),
                        size=1.0,
                        scale=np.array(scale, dtype=np.float64),
                        color=BLACK,
                    )
                )
                edges.append(edge)
                j += 1
    return edges


def create_random_shape(
    world,
    seed,
    cube_size=0.4,
    base_height=1.0,
    color=None,
    difficulty=None,
):
    """
    创建随机形状，将所有方块和边框都挂在一个 Xform `/RandomShape` 下，
    便于整体旋转和保存。

    返回 (group_xform, n_cubes, rotation_center)，其中 rotation_center 为世界坐标。
    """
    if color is None:
        color = np.array([0, 200, 255])

    positions = generate_random_block_positions(
        seed, num_blocks_min=4, num_blocks_max=10, difficulty=difficulty
    )

    # 先根据方块世界坐标选一个旋转中心（与之前基于方块中心的逻辑一致）
    cube_world_centers = []
    for ix, iy, iz in positions:
        pos = np.array(
            [
                ix * cube_size,
                iy * cube_size,
                base_height + (iz + 0.5) * cube_size,
            ],
            dtype=np.float64,
        )
        cube_world_centers.append(pos)
    rng = random.Random(seed)
    center_idx = rng.randint(0, len(cube_world_centers) - 1)
    rotation_center = cube_world_centers[center_idx]

    # 创建整体的 Xform，放在旋转中心位置
    group_prim = SingleXFormPrim(
        prim_path="/RandomShape",
        name="RandomShape",
        position=rotation_center,
    )
    world.scene.add(group_prim)

    # 在 Xform 下创建立方体和黑色边框，位置为相对旋转中心的局部坐标
    n_cubes = 0
    for i, world_center in enumerate(cube_world_centers):
        local_center = world_center - rotation_center
        cube_prim_path = f"/RandomShape/Cube_{i:02d}"
        cube = world.scene.add(
            VisualCuboid(
                prim_path=cube_prim_path,
                name=f"random_cube_{i}",
                position=local_center,
                size=cube_size,
                color=color,
            )
        )
        n_cubes += 1
        _add_cube_black_edges(
            world,
            cube_index=i,
            cube_center_pos=local_center,
            cube_size=cube_size,
            parent_prim_path="/RandomShape",
        )

    return group_prim, n_cubes, rotation_center
