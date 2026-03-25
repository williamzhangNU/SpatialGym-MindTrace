import os
import math
import json
from typing import Dict, Tuple, List, Optional, Iterable

import numpy as np


def rot_matrix(axis: str, angle_degrees: float) -> np.ndarray:
    a = math.radians(angle_degrees)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(f"unknown axis: {axis}")


def quat_from_axis_angle(axis: str, angle_degrees: float) -> np.ndarray:
    a = math.radians(angle_degrees) * 0.5
    s = math.sin(a)
    c = math.cos(a)
    if axis == "x":
        return np.array([c, s, 0.0, 0.0], dtype=np.float64)
    if axis == "y":
        return np.array([c, 0.0, s, 0.0], dtype=np.float64)
    if axis == "z":
        return np.array([c, 0.0, 0.0, s], dtype=np.float64)
    raise ValueError(f"unknown axis: {axis}")


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def rotate_point(point: np.ndarray, axis: str, angle_degrees: float, center: np.ndarray) -> np.ndarray:
    point = np.asarray(point, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    R = rot_matrix(axis, angle_degrees)
    return center + R @ (point - center)


def rotate_pose_about_axis(obj, axis: str, angle_degrees: float, center: np.ndarray) -> None:
    pos, orient = obj.get_world_pose()
    pos_np = pos.cpu().numpy() if hasattr(pos, "cpu") else np.array(pos, dtype=np.float64)
    q_np = orient.cpu().numpy() if hasattr(orient, "cpu") else np.array(orient, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)

    R = rot_matrix(axis, angle_degrees)
    new_pos = center + R @ (pos_np - center)

    dq = quat_from_axis_angle(axis, angle_degrees)
    new_q = quat_multiply(dq, q_np)
    obj.set_world_pose(position=new_pos, orientation=new_q)


def get_subtree(panel_name: str, net_def: dict) -> List[str]:
    out = [panel_name]
    for name, p in net_def.items():
        if p["parent"] == panel_name:
            out.extend(get_subtree(name, net_def))
    return out


def get_non_root_ancestor_chain(panel_name: str, net_def: dict) -> List[str]:
    chain = []
    current = net_def[panel_name]["parent"]
    while current is not None and net_def[current]["parent"] is not None:
        chain.append(current)
        current = net_def[current]["parent"]
    chain.reverse()
    return chain


def compute_fold_pivot(panel_name: str, net_def: dict, fold_history: dict, cube_size: float, z0: float) -> np.ndarray:
    panel = net_def[panel_name]
    parent_name = panel["parent"]
    if parent_name is None:
        raise ValueError(f"root panel cannot be folded: {panel_name}")

    pgx, pgy = net_def[parent_name]["grid_pos"]
    cgx, cgy = panel["grid_pos"]
    dx = cgx - pgx
    dy = cgy - pgy
    if (abs(dx) + abs(dy)) != 1:
        raise ValueError(f"panel '{panel_name}' not adjacent to parent '{parent_name}': dx={dx},dy={dy}")

    edge_x = (pgx + 0.5 * dx) * cube_size
    edge_y = (pgy + 0.5 * dy) * cube_size
    pivot = np.array([edge_x, edge_y, z0], dtype=np.float64)

    for anc in get_non_root_ancestor_chain(panel_name, net_def):
        if fold_history.get(anc) is not None:
            anc_pivot = fold_history[anc]["pivot"]
            anc_axis = net_def[anc]["fold_axis"]
            anc_angle = net_def[anc]["fold_angle"]
            pivot = rotate_point(pivot, anc_axis, anc_angle, anc_pivot)

    return pivot


def validate_fold(panel_name: str, net_def: dict, fold_history: dict) -> Tuple[bool, str]:
    if panel_name not in net_def:
        return False, f"unknown panel: {panel_name}"
    if net_def[panel_name]["parent"] is None:
        return False, f"root panel cannot be folded: {panel_name}"
    if fold_history.get(panel_name) is not None:
        return False, f"'{panel_name}' already folded"
    parent = net_def[panel_name]["parent"]
    if parent is not None and fold_history.get(parent) is None and net_def[parent]["parent"] is not None:
        return False, f"must fold parent '{parent}' first"
    return True, ""


def fold_panel(panel_name: str, faces: Dict[str, object], net_def: dict, fold_history: dict, cube_size: float, z0: float) -> str:
    ok, reason = validate_fold(panel_name, net_def, fold_history)
    if not ok:
        return f"[fold failed] {reason}"

    axis = net_def[panel_name]["fold_axis"]
    angle = net_def[panel_name]["fold_angle"]
    pivot = compute_fold_pivot(panel_name, net_def, fold_history, cube_size, z0)
    subtree = get_subtree(panel_name, net_def)
    for name in subtree:
        rotate_pose_about_axis(faces[name], axis, angle, pivot)
    fold_history[panel_name] = {"pivot": pivot.copy()}
    return f"[OK] folded '{panel_name}' axis={axis} angle={angle}"


def cube_fold_axis_angle_from_grid_delta(dx: int, dy: int) -> Tuple[str, float]:
    # Convention consistent with mental_folding.py / fold_cube_0.py.
    if dx == 0 and dy == 1:
        return "x", 90.0
    if dx == 0 and dy == -1:
        return "x", -90.0
    if dx == -1 and dy == 0:
        return "y", 90.0
    if dx == 1 and dy == 0:
        return "y", -90.0
    raise ValueError(f"invalid grid delta: dx={dx},dy={dy}")


def build_cube_net_def(layout: Dict[str, Tuple[int, int]], parent: Dict[str, Optional[str]]) -> dict:
    """
    layout: panel -> (gx,gy) integer grid coords
    parent: panel -> parent panel (root has None)
    Returns net_def compatible with fold_panel() above.
    """
    net_def = {}
    for name, (gx, gy) in layout.items():
        p = parent.get(name)
        entry = {"grid_pos": (int(gx), int(gy)), "parent": p, "fold_axis": None, "fold_angle": None}
        if p is not None:
            pgx, pgy = layout[p]
            dx, dy = int(gx - pgx), int(gy - pgy)
            axis, ang = cube_fold_axis_angle_from_grid_delta(dx, dy)
            entry["fold_axis"] = axis
            entry["fold_angle"] = float(ang)
        net_def[name] = entry
    return net_def


def save_metadata(out_root: str, payload: dict) -> str:
    os.makedirs(out_root, exist_ok=True)
    path = os.path.join(out_root, "metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


# ---------------------------------------------------------------------------
# Pure-math validation (no Isaac Sim)
# ---------------------------------------------------------------------------


def _topo_order_from_parent(parent: Dict[str, Optional[str]], root: str) -> List[str]:
    """Return a parent-first order excluding root."""
    children: Dict[str, List[str]] = {}
    for c, p in parent.items():
        if p is None:
            continue
        children.setdefault(p, []).append(c)
    out: List[str] = []
    q = list(children.get(root, []))
    while q:
        n = q.pop(0)
        out.append(n)
        q.extend(children.get(n, []))
    return out


def _subtree_from_parent(parent: Dict[str, Optional[str]], node: str) -> List[str]:
    children: Dict[str, List[str]] = {}
    for c, p in parent.items():
        if p is None:
            continue
        children.setdefault(p, []).append(c)
    out: List[str] = []
    stack = [node]
    while stack:
        u = stack.pop()
        out.append(u)
        for c in children.get(u, []):
            stack.append(c)
    return out


def _rotate_transform_about_axis(R: np.ndarray, t: np.ndarray, axis: str, angle_degrees: float, pivot: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate rigid transform (R,t) about world axis around pivot point."""
    rot = rot_matrix(axis, angle_degrees)
    t2 = pivot + rot @ (t - pivot)
    R2 = rot @ R
    return R2, t2


def _face_normal(R: np.ndarray) -> np.ndarray:
    return R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _snap_axis(v: np.ndarray, tol: float = 1e-5) -> Optional[Tuple[int, int, int]]:
    """Snap a vector to one of ±X/±Y/±Z, return integer axis tuple."""
    v = np.asarray(v, dtype=np.float64)
    axes = [
        np.array([1.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
    ]
    best = None
    best_dot = -1.0
    vn = v / (np.linalg.norm(v) + 1e-12)
    for a in axes:
        d = float(np.dot(vn, a))
        if d > best_dot:
            best_dot = d
            best = a
    if best is None:
        return None
    if abs(best_dot - 1.0) > tol:
        return None
    return int(best[0]), int(best[1]), int(best[2])


def validate_cube_net_layout(layout: Dict[str, Tuple[int, int]], parent: Dict[str, Optional[str]]) -> Tuple[bool, str]:
    """Basic 2D validity: 6 unique cells, connected by parent edges, adjacency is Manhattan."""
    if len(layout) != 6:
        return False, f"layout must have 6 faces, got {len(layout)}"
    if len(set(tuple(v) for v in layout.values())) != 6:
        return False, "layout has overlapping grid cells"
    roots = [k for k, p in parent.items() if p is None]
    if len(roots) != 1:
        return False, f"parent must have exactly 1 root, got {roots}"
    root = roots[0]
    if root not in layout:
        return False, f"root '{root}' missing in layout"
    # Check every non-root has parent and adjacency
    for k in layout.keys():
        p = parent.get(k)
        if k == root:
            continue
        if p is None:
            return False, f"non-root '{k}' has parent=None"
        if p not in layout:
            return False, f"parent '{p}' of '{k}' missing in layout"
        dx = int(layout[k][0] - layout[p][0])
        dy = int(layout[k][1] - layout[p][1])
        if abs(dx) + abs(dy) != 1:
            return False, f"'{k}' not adjacent to parent '{p}' (dx={dx},dy={dy})"
    # Connectivity via parent links
    seen = set([root])
    changed = True
    while changed:
        changed = False
        for k, p in parent.items():
            if p is None:
                continue
            if p in seen and k not in seen:
                seen.add(k)
                changed = True
    if len(seen) != 6:
        return False, f"net not connected via parent edges (reachable={sorted(seen)})"
    return True, "ok"


def simulate_fold_and_check(
    layout: Dict[str, Tuple[int, int]],
    parent: Dict[str, Optional[str]],
    fold_sequence: Optional[Iterable[str]] = None,
    cube_size: float = 1.0,
    z0: float = 0.0,
) -> Tuple[bool, dict]:
    """
    Pure-math fold simulation for debugging.
    Returns (ok, info). ok means the final face normals are exactly the 6 cube axes.
    """
    ok, reason = validate_cube_net_layout(layout, parent)
    if not ok:
        return False, {"reason": reason}

    root = [k for k, p in parent.items() if p is None][0]
    if fold_sequence is None:
        fold_sequence = _topo_order_from_parent(parent, root)
    fold_sequence = list(fold_sequence)

    net_def = build_cube_net_def(layout, parent)

    # R,t for each face: start in plane with normal +Z, centers at (gx*s, gy*s, z0)
    R: Dict[str, np.ndarray] = {k: np.eye(3, dtype=np.float64) for k in layout.keys()}
    t: Dict[str, np.ndarray] = {k: np.array([layout[k][0] * cube_size, layout[k][1] * cube_size, z0], dtype=np.float64) for k in layout.keys()}

    fold_history = {k: None for k in layout.keys()}
    actions: List[dict] = []

    def rotate_subtree(panel_name: str, axis: str, angle: float, pivot: np.ndarray) -> None:
        for name in _subtree_from_parent(parent, panel_name):
            R[name], t[name] = _rotate_transform_about_axis(R[name], t[name], axis, angle, pivot)

    for name in fold_sequence:
        if name == root:
            continue
        if name not in net_def:
            return False, {"reason": f"unknown face in fold_sequence: {name}"}
        # emulate fold_panel pivot computation using current fold_history
        try:
            pivot = compute_fold_pivot(name, net_def, fold_history, cube_size, z0)
        except Exception as e:
            return False, {"reason": f"pivot failed for '{name}': {e}"}
        axis = net_def[name]["fold_axis"]
        angle = net_def[name]["fold_angle"]
        rotate_subtree(name, axis, angle, pivot)
        fold_history[name] = {"pivot": pivot.copy()}
        actions.append({"face": name, "axis": axis, "angle": float(angle), "pivot": [float(x) for x in pivot.tolist()]})

    snapped = {}
    for k in layout.keys():
        n = _face_normal(R[k])
        a = _snap_axis(n)
        snapped[k] = {"normal": [float(x) for x in (n / (np.linalg.norm(n) + 1e-12)).tolist()], "axis": a}

    axes = [v["axis"] for v in snapped.values()]
    if any(a is None for a in axes):
        return False, {"reason": "some normals not axis-aligned", "snapped": snapped, "actions": actions, "fold_sequence": fold_sequence}
    if len(set(axes)) != 6:
        return False, {"reason": "duplicate face normals (net doesn't close to cube)", "snapped": snapped, "actions": actions, "fold_sequence": fold_sequence}
    want = {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)}
    if set(axes) != want:
        return False, {"reason": "unexpected axis set", "snapped": snapped, "actions": actions, "fold_sequence": fold_sequence}
    return True, {"reason": "ok", "snapped": snapped, "actions": actions, "fold_sequence": fold_sequence}

