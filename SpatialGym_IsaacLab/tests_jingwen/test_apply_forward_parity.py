"""Parity test: tensor ``apply_forward_tensor`` vs. original Python ``_apply_forward``.

Validates that the new tensor implementation produces byte-for-byte identical
output to the reference Python loop preserved in ``/home/user/logic``. Covers
the multi-step revert semantics, 2-edge adjacency check, mixed-action batches,
and bbox boundaries.

Runs without IsaacSim — pure torch + python.

Usage::

    python tests_jingwen/test_apply_forward_parity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import importlib.util
import types

import torch

# Pure-torch parity test: stub out isaaclab + spatial_gym.core to avoid the
# ``carb``/IsaacLab dependency chain. We only exercise tensor logic.
REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization"


def _stub(name: str, **attrs) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


_stub("isaaclab")
_stub("isaaclab.sim")
_stub("isaaclab.assets", AssetBaseCfg=type("AssetBaseCfg", (), {}))
_stub("spatial_gym")
_stub("spatial_gym.core", make_act_idx=lambda actions: {a: i + 1 for i, a in enumerate(actions)})
_stub("spatial_gym.core.assets", AssetEntry=type("AssetEntry", (), {}))
_stub("spatial_gym.core.utils")
_stub("spatial_gym.core.utils.rotation", euler_xyz_to_quat=lambda *a: (1.0, 0.0, 0.0, 0.0))


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_PKG = "_camreloc_pkg"
_pkg = types.ModuleType(_PKG)
_pkg.__path__ = [str(SRC)]
sys.modules[_PKG] = _pkg

constants = _load_module(f"{_PKG}.constants", SRC / "constants.py")
scene_utils = _load_module(f"{_PKG}.scene_utils", SRC / "scene_utils.py")
nav_utils = _load_module(f"{_PKG}.navigation_utils", SRC / "navigation_utils.py")

apply_forward_tensor = nav_utils.apply_forward_tensor
build_adjacency_tensor = nav_utils.build_adjacency_tensor
WalkableData = scene_utils.WalkableData
DIR_MAP = constants.DIR_MAP
FORWARD_DX = constants.FORWARD_DX
FORWARD_DY = constants.FORWARD_DY


# -- Reference Python implementation (copied from /home/user/logic) ------------

def reference_apply_forward(
    pos_idx: torch.Tensor,         # (n, 2) long
    yaw_idx: torch.Tensor,         # (n,) long
    multiplier: torch.Tensor,      # (n,) long
    is_move: torch.Tensor,         # (n,) bool
    variation_ids: torch.Tensor,   # (n,) long
    adjacency_dicts: dict[int, dict[tuple[int, int], list[int]]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference: faithful re-implementation of the original env._apply_forward
    Python loop, applied to a batch of envs.

    For each env independently:
        - Snapshot orig pos
        - For each step in 1..multiplier: 2-edge adjacency check; advance or
          revert-and-flag-blocked
    """
    n = pos_idx.shape[0]
    out_pos = pos_idx.clone()
    out_blocked = torch.zeros(n, dtype=torch.bool, device=pos_idx.device)

    for env_idx in range(n):
        if not bool(is_move[env_idx].item()):
            continue
        steps = int(multiplier[env_idx].item())
        if steps <= 0:
            continue

        yaw = int(yaw_idx[env_idx].item())
        var_id = int(variation_ids[env_idx].item())
        var_adj = adjacency_dicts.get(var_id, {})

        orig_x = int(out_pos[env_idx, 0].item())
        orig_y = int(out_pos[env_idx, 1].item())

        for _ in range(steps):
            dix, diy = FORWARD_DX[yaw], FORWARD_DY[yaw]
            cur_ix = int(out_pos[env_idx, 0].item())
            cur_iy = int(out_pos[env_idx, 1].item())
            d_idx = DIR_MAP.get((dix, diy))
            if d_idx is None:
                break
            mid_ix, mid_iy = cur_ix + dix, cur_iy + diy
            adj1 = var_adj.get((cur_ix, cur_iy))
            adj2 = var_adj.get((mid_ix, mid_iy))
            if (adj1 is not None and adj1[d_idx]
                    and adj2 is not None and adj2[d_idx]):
                out_pos[env_idx, 0] = mid_ix + dix
                out_pos[env_idx, 1] = mid_iy + diy
            else:
                out_pos[env_idx, 0] = orig_x
                out_pos[env_idx, 1] = orig_y
                out_blocked[env_idx] = True
                break

    return out_pos, out_blocked


# -- Mock variations -----------------------------------------------------------

def make_corridor(length: int) -> WalkableData:
    """Straight east-west corridor (length cells in x, single y).

    East-only adjacency: each cell can step east into the next, except the
    last. West works likewise. North/South always blocked.
    """
    cells = {(x, 0) for x in range(length)}
    adj: dict[tuple[int, int], list[int]] = {}
    for x in range(length):
        # [E, N, W, S]
        adj[(x, 0)] = [
            int(x + 1 < length),  # E
            0,                    # N
            int(x - 1 >= 0),      # W
            0,                    # S
        ]
    return WalkableData(cells=cells, adjacency=adj, pairs=[], step=0.25)


def make_open_grid(width: int, height: int) -> WalkableData:
    """Width × height grid, all cells walkable, all 4-direction adjacency open
    where the neighbour exists. Closed borders.
    """
    cells = {(x, y) for x in range(width) for y in range(height)}
    adj: dict[tuple[int, int], list[int]] = {}
    for x in range(width):
        for y in range(height):
            adj[(x, y)] = [
                int(x + 1 < width),   # E
                int(y + 1 < height),  # N
                int(x - 1 >= 0),      # W
                int(y - 1 >= 0),      # S
            ]
    return WalkableData(cells=cells, adjacency=adj, pairs=[], step=0.25)


# -- Test runner ---------------------------------------------------------------

def build_stack(
    variations: dict[int, WalkableData], device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, dict[tuple[int, int], list[int]]]]:
    """Build (adj_t_stack, adj_offsets, adjacency_dicts) for both impls."""
    per_var: dict[int, tuple[torch.Tensor, tuple[int, int]]] = {}
    for v_id, wd in variations.items():
        per_var[v_id] = build_adjacency_tensor(wd, device)

    V = max(variations.keys()) + 1
    max_W = max(t.shape[0] for t, _ in per_var.values())
    max_H = max(t.shape[1] for t, _ in per_var.values())

    stack = torch.zeros((V, max_W, max_H, 4), dtype=torch.bool, device=device)
    offsets = torch.zeros((V, 2), dtype=torch.long, device=device)
    for v_id, (t, off) in per_var.items():
        stack[v_id, :t.shape[0], :t.shape[1]] = t
        offsets[v_id] = torch.tensor(off, dtype=torch.long, device=device)

    adj_dicts = {v_id: variations[v_id].adjacency for v_id in variations}
    return stack, offsets, adj_dicts


def run_case(
    name: str,
    variations: dict[int, WalkableData],
    pos: list[tuple[int, int]],
    yaw: list[int],
    multiplier: list[int],
    is_move: list[bool],
    var_ids: list[int],
    device: torch.device,
) -> bool:
    """Run one parity test. Returns True if pass."""
    pos_t = torch.tensor(pos, dtype=torch.long, device=device)
    yaw_t = torch.tensor(yaw, dtype=torch.long, device=device)
    mul_t = torch.tensor(multiplier, dtype=torch.long, device=device)
    move_t = torch.tensor(is_move, dtype=torch.bool, device=device)
    var_t = torch.tensor(var_ids, dtype=torch.long, device=device)

    fdx_t = torch.tensor(FORWARD_DX, dtype=torch.long, device=device)
    fdy_t = torch.tensor(FORWARD_DY, dtype=torch.long, device=device)

    stack, offsets, adj_dicts = build_stack(variations, device)

    ref_pos, ref_blocked = reference_apply_forward(
        pos_t, yaw_t, mul_t, move_t, var_t, adj_dicts,
    )
    new_pos, new_blocked = apply_forward_tensor(
        pos_t, yaw_t, mul_t, move_t, var_t, stack, offsets, fdx_t, fdy_t,
    )

    pos_match = torch.equal(ref_pos, new_pos)
    blocked_match = torch.equal(ref_blocked, new_blocked)

    if pos_match and blocked_match:
        print(f"  PASS  {name}")
        return True

    print(f"  FAIL  {name}")
    print(f"    ref pos:    {ref_pos.tolist()}")
    print(f"    new pos:    {new_pos.tolist()}")
    print(f"    ref blocked:{ref_blocked.tolist()}")
    print(f"    new blocked:{new_blocked.tolist()}")
    return False


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}")

    all_pass = True

    # Case 1: noop / multiplier=0 — no movement, no blocked
    all_pass &= run_case(
        "C1 multiplier=0",
        {0: make_corridor(5)},
        pos=[(2, 0)], yaw=[0], multiplier=[0], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 2: single step east, succeeds
    all_pass &= run_case(
        "C2 multiplier=1, succeeds (east, mid corridor)",
        {0: make_corridor(5)},
        pos=[(1, 0)], yaw=[0], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 3: single step east, blocked at boundary
    all_pass &= run_case(
        "C3 multiplier=1, blocked at boundary",
        {0: make_corridor(5)},
        pos=[(3, 0)], yaw=[0], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 4: multiplier=2, step 2 blocked → all-or-nothing revert
    all_pass &= run_case(
        "C4 multiplier=2, second step blocked (revert to orig)",
        {0: make_corridor(5)},
        pos=[(1, 0)], yaw=[0], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 5: multiplier=2, both succeed
    all_pass &= run_case(
        "C5 multiplier=2, both succeed",
        {0: make_corridor(10)},
        pos=[(1, 0)], yaw=[0], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 6: multiplier=3, all succeed
    all_pass &= run_case(
        "C6 multiplier=3, all succeed",
        {0: make_corridor(10)},
        pos=[(1, 0)], yaw=[0], multiplier=[3], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 7: multiplier=3, third step blocked → revert all the way
    all_pass &= run_case(
        "C7 multiplier=3, third step blocked (revert to orig)",
        {0: make_corridor(7)},
        pos=[(1, 0)], yaw=[0], multiplier=[3], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 8: not move action — pos unchanged, blocked False
    all_pass &= run_case(
        "C8 is_move=False (turn or done)",
        {0: make_corridor(5)},
        pos=[(2, 0)], yaw=[0], multiplier=[3], is_move=[False], var_ids=[0],
        device=device,
    )

    # Case 9: mixed batch — 4 envs (move, turn, done-ish, blocked)
    grid = make_open_grid(5, 5)
    all_pass &= run_case(
        "C9 mixed batch: move/turn/move-blocked/move-success",
        {0: grid},
        pos=[(2, 2), (0, 0), (4, 4), (1, 1)],
        yaw=[0, 1, 0, 0],   # E, N, E (off grid), E
        multiplier=[1, 1, 1, 2],
        is_move=[True, False, True, True],
        var_ids=[0, 0, 0, 0],
        device=device,
    )

    # Case 10: multiple variations with different bboxes
    all_pass &= run_case(
        "C10 multiple variations (var 0 = small corridor, var 1 = open grid)",
        {0: make_corridor(3), 1: make_open_grid(4, 4)},
        pos=[(0, 0), (1, 1)],
        yaw=[0, 1],
        multiplier=[1, 2],
        is_move=[True, True],
        var_ids=[0, 1],
        device=device,
    )

    # Case 11: variation with negative coordinates (offset != 0)
    cells_neg = {(-2, -1), (-1, -1), (0, -1), (1, -1)}
    adj_neg = {
        (-2, -1): [1, 0, 0, 0],
        (-1, -1): [1, 0, 1, 0],
        (0, -1):  [1, 0, 1, 0],
        (1, -1):  [0, 0, 1, 0],
    }
    var_neg = WalkableData(cells=cells_neg, adjacency=adj_neg, pairs=[], step=0.25)
    all_pass &= run_case(
        "C11 negative coordinates (offset shift)",
        {0: var_neg},
        pos=[(-1, -1)], yaw=[0], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 12: out-of-bbox cell (cur_local would be < 0) → blocked
    all_pass &= run_case(
        "C12 cur outside bbox → blocked",
        {0: make_corridor(5)},
        pos=[(-1, 0)], yaw=[0], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 13: yaw turning back (West direction)
    all_pass &= run_case(
        "C13 west move from middle of corridor",
        {0: make_corridor(5)},
        pos=[(3, 0)], yaw=[2], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )

    # Case 14: yaw 1 (North) — corridor has no N adjacency, immediately blocked
    all_pass &= run_case(
        "C14 north move into closed border",
        {0: make_corridor(5)},
        pos=[(2, 0)], yaw=[1], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )

    print()
    if all_pass:
        print("ALL PARITY TESTS PASS ✅")
        return 0
    print("PARITY TESTS FAILED ❌")
    return 1


if __name__ == "__main__":
    sys.exit(main())
