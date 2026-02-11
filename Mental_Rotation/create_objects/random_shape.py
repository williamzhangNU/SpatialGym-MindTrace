import random
import numpy as np
from isaacsim.core.api.objects import VisualCuboid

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


def create_random_shape(world, seed, cube_size=0.4, base_height=1.0, color=None, difficulty=None):
    
    if color is None:
        color = np.array([0, 200, 255])

    positions = generate_random_block_positions(seed, num_blocks_min=4, num_blocks_max=10, difficulty=difficulty)
    cubes = []
    for i, (ix, iy, iz) in enumerate(positions):
        pos = np.array([
            ix * cube_size,
            iy * cube_size,
            base_height + (iz + 0.5) * cube_size,
        ])
        cube = world.scene.add(
            VisualCuboid(
                prim_path=f"/World/random_shape_cube_{i}",
                name=f"random_cube_{i}",
                position=pos,
                size=cube_size,
                color=color,
            )
        )
        cubes.append(cube)
    return cubes
