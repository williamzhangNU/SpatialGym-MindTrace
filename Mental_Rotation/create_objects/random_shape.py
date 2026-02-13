import random
import numpy as np
from isaacsim.core.api.objects import VisualCuboid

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


def _add_cube_black_edges(world, cube_index, cube_center_pos, cube_size, edge_thickness=None):
    """添加 12 条黑色边，与立方体同级（不放在立方体下），避免继承父级材质导致显示为蓝。
    返回这些边对应的 prim 列表，便于一起参与旋转。"""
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
                edge_prim_path = f"/World/random_shape_cube{cube_index}_edge_{j}"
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


def create_random_shape(world, seed, cube_size=0.4, base_height=1.0, color=None, difficulty=None):
    
    if color is None:
        color = np.array([0, 200, 255])

    positions = generate_random_block_positions(seed, num_blocks_min=4, num_blocks_max=10, difficulty=difficulty)
    cubes = []
    all_edges = []
    for i, (ix, iy, iz) in enumerate(positions):
        pos = np.array([
            ix * cube_size,
            iy * cube_size,
            base_height + (iz + 0.5) * cube_size,
        ], dtype=np.float64)
        cube_prim_path = f"/World/random_shape_cube_{i}"
        cube = world.scene.add(
            VisualCuboid(
                prim_path=cube_prim_path,
                name=f"random_cube_{i}",
                position=pos,
                size=cube_size,
                color=color,
            )
        )
        cubes.append(cube)
        # 边框与立方体同级（不放在立方体下），避免继承父级材质；并参与旋转
        all_edges.extend(_add_cube_black_edges(world, cube_index=i, cube_center_pos=pos, cube_size=cube_size))
    # 返回 (所有物体列表, 正方体个数)，便于调用方只从正方体里选旋转中心
    return cubes + all_edges, len(cubes)
