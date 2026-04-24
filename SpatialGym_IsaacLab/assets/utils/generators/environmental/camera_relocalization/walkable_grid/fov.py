"""Ray-cast FOV visibility for walkable grid states."""

from __future__ import annotations

import math


def weighted_visible_cells(
    ix: int, iy: int, yaw_idx: int,
    walkable: set[tuple[int, int]],
    *,
    room_cells: set[tuple[int, int]] | None = None,
    height_map: dict[tuple[int, int], float] | None = None,
    camera_height: float = 1.6,
    h_fov_deg: float = 90.0,
    v_fov_deg: float = 90.0,
    h_rays: int = 30,
    v_rays: int = 30,
    max_range: int = 30,
    skip_near: int = 1,
    grid_step: float = 0.25,
) -> dict[tuple[int, int], float]:
    """3D ray casting visibility from (ix, iy) facing yaw_idx.

    Weight = (fraction of rays reaching cell) / distance.
    """
    yaw_angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    center = yaw_angles[yaw_idx]
    half_h_fov = math.radians(h_fov_deg / 2)

    # 2D fallback (no height data)
    if room_cells is None or height_map is None:
        vis: dict[tuple[int, int], float] = {}
        for i in range(h_rays):
            angle = center - half_h_fov + (2 * half_h_fov * i / max(h_rays - 1, 1))
            dx = math.cos(angle)
            dy = math.sin(angle)
            for step in range(1, max_range):
                cix = round(ix + dx * step)
                ciy = round(iy + dy * step)
                if (cix, ciy) not in walkable:
                    break
                if step > skip_near:
                    w = 1.0 / step
                    if (cix, ciy) not in vis or vis[(cix, ciy)] < w:
                        vis[(cix, ciy)] = w
        return vis

    # -- 3D ray casting mode --
    half_v_fov = math.radians(v_fov_deg / 2)
    cam_z = camera_height

    v_angles: list[float] = []
    for j in range(v_rays):
        v_angles.append(-half_v_fov + (2 * half_v_fov * j / max(v_rays - 1, 1)))

    ray_counts: dict[tuple[int, int], int] = {}
    ray_dists: dict[tuple[int, int], float] = {}

    for i in range(h_rays):
        h_angle = center - half_h_fov + (2 * half_h_fov * i / max(h_rays - 1, 1))
        cos_h = math.cos(h_angle)
        sin_h = math.sin(h_angle)

        for j, v_angle in enumerate(v_angles):
            cos_v = math.cos(v_angle)
            sin_v = math.sin(v_angle)

            rdx = cos_h * cos_v
            rdy = sin_h * cos_v
            rdz = sin_v

            for step in range(1, max_range):
                rx = ix + rdx * step
                ry = iy + rdy * step
                rz = cam_z + rdz * step * grid_step

                cix = round(rx)
                ciy = round(ry)
                cell = (cix, ciy)

                if rz <= 0:
                    if step > skip_near and cell in room_cells:
                        ray_counts[cell] = ray_counts.get(cell, 0) + 1
                        d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                        if cell not in ray_dists or d < ray_dists[cell]:
                            ray_dists[cell] = d
                    break

                if cell not in room_cells:
                    break

                obs_h = height_map.get(cell, 0.0)
                if obs_h > 0 and rz <= obs_h:
                    if step > skip_near:
                        ray_counts[cell] = ray_counts.get(cell, 0) + 1
                        d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                        if cell not in ray_dists or d < ray_dists[cell]:
                            ray_dists[cell] = d
                    break

                if step > skip_near:
                    ray_counts[cell] = ray_counts.get(cell, 0) + 1
                    d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                    if cell not in ray_dists or d < ray_dists[cell]:
                        ray_dists[cell] = d

    vis: dict[tuple[int, int], float] = {}
    total_rays = h_rays * v_rays
    for cell, count in ray_counts.items():
        d = ray_dists.get(cell, 1.0)
        vis[cell] = (count / total_rays) / max(d, 1.0)

    return vis
