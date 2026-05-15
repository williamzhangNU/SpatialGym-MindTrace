"""Unit tests for ``apply_forward_tensor`` — covers both default and
``check_goal=True`` semantics.

Two test groups:

- **Parity (check_goal=False)**: tensor impl vs. a reference Python loop. Locks
  the legacy CR forward-kinematics semantics (all-or-nothing revert,
  2-edge adjacency, multi-step). Covers ``C1`` … ``C14``.
- **Goal-check (check_goal=True)**: assertion vs. expected outcome (no
  reference impl since the goal-stop semantics is new in Phase A). Covers
  ``G1`` … ``G5`` — pathological ``cur==goal``, ``end==goal``, ``mid==goal``,
  ``mid wins`` tie-break, and ``blocked-before-goal``.

Runs without IsaacSim — pure torch + Python.

Usage::

    python tests_jingwen/test_apply_forward_parity.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import torch


# ``environmental.constants`` imports ``StateNode`` from ``spatial_gym.core``,
# which transitively pulls IsaacLab/carb. Stub it out so this script runs
# under plain Python.
REPO = Path(__file__).resolve().parent.parent
ENV_PKG = REPO / "source/spatial_gym_environmental/spatial_gym/environmental"


def _stub(name: str, **attrs) -> types.ModuleType:
    mod = sys.modules.get(name) or types.ModuleType(name)
    sys.modules[name] = mod
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


@dataclass(frozen=True)
class _StubStateNode:
    pass


_stub("spatial_gym")
_stub("spatial_gym.core", StateNode=_StubStateNode)


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load ``environmental.constants`` first (provides FORWARD_DX/DY), then a
# minimal stub of ``environmental.utils.scene`` so ``navigation`` can import
# ``WalkableData``. We don't actually need scene.py's full content here.
_stub("spatial_gym.environmental")
_stub("spatial_gym.environmental.utils")

constants = _load_module(
    "spatial_gym.environmental.constants", ENV_PKG / "constants.py",
)


@dataclass
class WalkableData:
    cells: set[tuple[int, int]]
    adjacency: dict[tuple[int, int], list[int]]
    pairs: list[dict]
    step: float


_stub("spatial_gym.environmental.utils.scene", WalkableData=WalkableData)

nav = _load_module(
    "spatial_gym.environmental.utils.navigation",
    ENV_PKG / "utils/navigation.py",
)

apply_forward_tensor = nav.apply_forward_tensor
build_adjacency_tensor = nav.build_adjacency_tensor
FORWARD_DX = constants.FORWARD_DX
FORWARD_DY = constants.FORWARD_DY

# DIR_MAP is preprocess-internal (no longer in runtime constants). Define
# locally for the reference Python loop.
DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


# -- Reference Python implementation (check_goal=False) ------------------------

def reference_apply_forward(
    pos_idx: torch.Tensor,
    yaw_idx: torch.Tensor,
    multiplier: torch.Tensor,
    is_move: torch.Tensor,
    variation_ids: torch.Tensor,
    adjacency_dicts: dict[int, dict[tuple[int, int], list[int]]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-env Python loop — locks legacy all-or-nothing semantics."""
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
    """Straight east-west corridor (``length`` cells in x, single y)."""
    cells = {(x, 0) for x in range(length)}
    adj: dict[tuple[int, int], list[int]] = {}
    for x in range(length):
        adj[(x, 0)] = [
            int(x + 1 < length),  # E
            0,                    # N
            int(x - 1 >= 0),      # W
            0,                    # S
        ]
    return WalkableData(cells=cells, adjacency=adj, pairs=[], step=0.25)


def make_open_grid(width: int, height: int) -> WalkableData:
    """``width × height`` grid, all cells walkable, closed borders."""
    cells = {(x, y) for x in range(width) for y in range(height)}
    adj: dict[tuple[int, int], list[int]] = {}
    for x in range(width):
        for y in range(height):
            adj[(x, y)] = [
                int(x + 1 < width),
                int(y + 1 < height),
                int(x - 1 >= 0),
                int(y - 1 >= 0),
            ]
    return WalkableData(cells=cells, adjacency=adj, pairs=[], step=0.25)


# -- Stack builder + runners ---------------------------------------------------

def build_stack(
    variations: dict[int, WalkableData], device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, dict[tuple[int, int], list[int]]]]:
    """Build ``(adj_t_stack, adj_offsets, adjacency_dicts)`` for both impls."""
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


def run_parity_case(
    name: str,
    variations: dict[int, WalkableData],
    pos: list[tuple[int, int]],
    yaw: list[int],
    multiplier: list[int],
    is_move: list[bool],
    var_ids: list[int],
    device: torch.device,
) -> bool:
    """Tensor impl vs. reference Python loop, ``check_goal=False`` only."""
    pos_t = torch.tensor(pos, dtype=torch.long, device=device)
    yaw_t = torch.tensor(yaw, dtype=torch.long, device=device)
    mul_t = torch.tensor(multiplier, dtype=torch.long, device=device)
    move_t = torch.tensor(is_move, dtype=torch.bool, device=device)
    var_t = torch.tensor(var_ids, dtype=torch.long, device=device)
    stack, offsets, adj_dicts = build_stack(variations, device)

    ref_pos, ref_blocked = reference_apply_forward(
        pos_t, yaw_t, mul_t, move_t, var_t, adj_dicts,
    )
    new_pos, new_blocked, goal_entered, walked = apply_forward_tensor(
        pos_t, yaw_t, mul_t, move_t, var_t, stack, offsets,
    )
    # check_goal=False sanity: goal_entered all False, blocked agrees with ref.
    pos_ok = torch.equal(ref_pos, new_pos)
    blk_ok = torch.equal(ref_blocked, new_blocked)
    ge_ok = bool(goal_entered.any().item()) is False
    if pos_ok and blk_ok and ge_ok:
        print(f"  PASS  {name}")
        return True
    print(f"  FAIL  {name}")
    print(f"    ref pos {ref_pos.tolist()} new pos {new_pos.tolist()}")
    print(f"    ref blk {ref_blocked.tolist()} new blk {new_blocked.tolist()}")
    print(f"    goal_entered {goal_entered.tolist()}")
    print(f"    walked {walked.tolist()}")
    return False


def run_goal_case(
    name: str,
    variation: WalkableData,
    pos: tuple[int, int],
    yaw: int,
    multiplier: int,
    goal_pos: tuple[int, int],
    expected: dict,
    device: torch.device,
) -> bool:
    """Single-env ``check_goal=True`` case against explicit ``expected`` dict."""
    pos_t = torch.tensor([pos], dtype=torch.long, device=device)
    yaw_t = torch.tensor([yaw], dtype=torch.long, device=device)
    mul_t = torch.tensor([multiplier], dtype=torch.long, device=device)
    move_t = torch.tensor([True], dtype=torch.bool, device=device)
    var_t = torch.tensor([0], dtype=torch.long, device=device)
    goal_t = torch.tensor([goal_pos], dtype=torch.long, device=device)
    stack, offsets, _ = build_stack({0: variation}, device)

    new_pos, new_blocked, goal_entered, walked = apply_forward_tensor(
        pos_t, yaw_t, mul_t, move_t, var_t, stack, offsets,
        check_goal=True, goal_pos=goal_t,
    )
    actual = {
        "pos": new_pos[0].tolist(),
        "blocked": bool(new_blocked[0]),
        "goal_entered": bool(goal_entered[0]),
        "walked": int(walked[0]),
    }
    ok = all(actual[k] == v for k, v in expected.items())
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {actual}"
          + ("" if ok else f"  expected {expected}"))
    return ok


# -- Main ---------------------------------------------------------------------

def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}\n")
    print("== Parity (check_goal=False) ==")

    all_pass = True

    all_pass &= run_parity_case(
        "C1 multiplier=0", {0: make_corridor(5)},
        pos=[(2, 0)], yaw=[0], multiplier=[0], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C2 multiplier=1, succeeds", {0: make_corridor(5)},
        pos=[(1, 0)], yaw=[0], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C3 multiplier=1, blocked at boundary", {0: make_corridor(5)},
        pos=[(3, 0)], yaw=[0], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C4 multiplier=2, second step blocked (revert)", {0: make_corridor(5)},
        pos=[(1, 0)], yaw=[0], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C5 multiplier=2, both succeed", {0: make_corridor(10)},
        pos=[(1, 0)], yaw=[0], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C6 multiplier=3, all succeed", {0: make_corridor(10)},
        pos=[(1, 0)], yaw=[0], multiplier=[3], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C7 multiplier=3, third step blocked (revert)", {0: make_corridor(7)},
        pos=[(1, 0)], yaw=[0], multiplier=[3], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C8 is_move=False", {0: make_corridor(5)},
        pos=[(2, 0)], yaw=[0], multiplier=[3], is_move=[False], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C9 mixed batch", {0: make_open_grid(5, 5)},
        pos=[(2, 2), (0, 0), (4, 4), (1, 1)], yaw=[0, 1, 0, 0],
        multiplier=[1, 1, 1, 2], is_move=[True, False, True, True],
        var_ids=[0, 0, 0, 0], device=device,
    )
    all_pass &= run_parity_case(
        "C10 multiple variations",
        {0: make_corridor(3), 1: make_open_grid(4, 4)},
        pos=[(0, 0), (1, 1)], yaw=[0, 1], multiplier=[1, 2],
        is_move=[True, True], var_ids=[0, 1], device=device,
    )

    # C11: variation with negative coordinates (offset != 0)
    cells_neg = {(-2, -1), (-1, -1), (0, -1), (1, -1)}
    adj_neg = {
        (-2, -1): [1, 0, 0, 0], (-1, -1): [1, 0, 1, 0],
        (0, -1): [1, 0, 1, 0], (1, -1): [0, 0, 1, 0],
    }
    all_pass &= run_parity_case(
        "C11 negative coordinates",
        {0: WalkableData(cells=cells_neg, adjacency=adj_neg, pairs=[], step=0.25)},
        pos=[(-1, -1)], yaw=[0], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C12 cur outside bbox → blocked", {0: make_corridor(5)},
        pos=[(-1, 0)], yaw=[0], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C13 west move from middle", {0: make_corridor(5)},
        pos=[(3, 0)], yaw=[2], multiplier=[2], is_move=[True], var_ids=[0],
        device=device,
    )
    all_pass &= run_parity_case(
        "C14 north into closed border", {0: make_corridor(5)},
        pos=[(2, 0)], yaw=[1], multiplier=[1], is_move=[True], var_ids=[0],
        device=device,
    )

    print("\n== Goal-check (check_goal=True) ==")
    open_grid = make_open_grid(10, 10)

    # G1: cur == goal at step 0 (pathological init==goal) → no walk, goal_entered True.
    all_pass &= run_goal_case(
        "G1 cur==goal pathological", open_grid,
        pos=(3, 3), yaw=0, multiplier=3, goal_pos=(3, 3),
        expected={"pos": [3, 3], "blocked": False, "goal_entered": True, "walked": 0},
        device=device,
    )
    # G2: end-of-step-1 == goal → partial walk, walked=2 (full step iterations).
    all_pass &= run_goal_case(
        "G2 end-of-step-1 == goal", open_grid,
        pos=(0, 0), yaw=0, multiplier=3, goal_pos=(4, 0),
        expected={"pos": [4, 0], "blocked": False, "goal_entered": True, "walked": 2},
        device=device,
    )
    # G3: mid-of-step-0 == goal (odd-cell offset) → walked=1, pos=mid.
    all_pass &= run_goal_case(
        "G3 mid-of-step-0 == goal", open_grid,
        pos=(0, 0), yaw=0, multiplier=3, goal_pos=(1, 0),
        expected={"pos": [1, 0], "blocked": False, "goal_entered": True, "walked": 1},
        device=device,
    )
    # G4: blocked before goal — partial revert wins over goal-entry (goal never reached).
    # Block east from (2, 0); goal at (4, 0). Agent walks to (2, 0) at step 0 (cur=(0,0)
    # → end=(2,0)), then step 1 has cur=(2,0) blocked east → revert all → pos=(0,0).
    cells_blk = {(x, 0) for x in range(10)}
    adj_blk: dict[tuple[int, int], list[int]] = {}
    for x in range(10):
        adj_blk[(x, 0)] = [
            int(x + 1 < 10 and x != 2),  # block east from (2,0)
            0,
            int(x - 1 >= 0),
            0,
        ]
    blocked_corridor = WalkableData(cells=cells_blk, adjacency=adj_blk, pairs=[], step=0.25)
    all_pass &= run_goal_case(
        "G4 blocked-before-goal: revert wins", blocked_corridor,
        pos=(0, 0), yaw=0, multiplier=3, goal_pos=(4, 0),
        expected={"pos": [0, 0], "blocked": True, "goal_entered": False, "walked": 0},
        device=device,
    )
    # G5: mid-wins tie-break — both mid AND end would be goal-equal in principle,
    # but mid wins. Construct goal == mid at step 1 with end also passable.
    # pos=(0,0), yaw=E, mf=2. Step 0: cur=(0,0), mid=(1,0), end=(2,0).
    # Step 1: cur=(2,0), mid=(3,0), end=(4,0). Set goal=(3,0) (= mid of step 1).
    all_pass &= run_goal_case(
        "G5 mid wins tie-break (stops at mid even if end passable)", open_grid,
        pos=(0, 0), yaw=0, multiplier=2, goal_pos=(3, 0),
        expected={"pos": [3, 0], "blocked": False, "goal_entered": True, "walked": 2},
        device=device,
    )

    print()
    if all_pass:
        print("ALL TESTS PASS ✅")
        return 0
    print("TESTS FAILED ❌")
    return 1


if __name__ == "__main__":
    sys.exit(main())
