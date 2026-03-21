"""Sanity tests for mental rotation discrete-grid utilities.

Run: python scripts/debug/test_rotation_utils.py
"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
app_launcher = AppLauncher(parser.parse_args(["--headless"]))

# --- isaaclab imports after AppLauncher init ---
import math

import torch
from isaaclab.utils.math import quat_error_magnitude, quat_from_angle_axis, quat_mul

from spatial_gym.core.utils.rotation import quat_normalize
from spatial_gym.figural.mental_rotation.rotation_utils import (
    ACTION_NAMES,
    _deltas,
    build_reachable_map,
    random_grid_quaternion,
    shortest_rotation_sequence,
)

dev = torch.device("cpu")
q_id = torch.tensor([1.0, 0, 0, 0], device=dev)

# 1. Single +x 90° step
q_x90 = quat_from_angle_axis(
    torch.tensor([math.radians(90.0)], device=dev),
    torch.tensor([[1.0, 0, 0]], device=dev),
).squeeze(0)
assert shortest_rotation_sequence(q_id, q_x90, 90.0) == ["+x"]
assert shortest_rotation_sequence(q_id, q_id, 90.0) == []
print("PASS: single step & identity")

# 2. Reachable map depth≤2 at 90°
rmap = build_reachable_map(q_id, 90.0, max_steps=2)
assert len(rmap[1]) == 6
for d, entries in rmap.items():
    assert all(len(a) == d for _, a in entries)
print(f"PASS: reachable depth≤2 → {sum(len(v) for v in rmap.values())} poses")

# 3. Round-trip at 30° step
gen = torch.Generator(device=dev).manual_seed(42)
q_a = random_grid_quaternion(30.0, dev, gen)
q_b = random_grid_quaternion(30.0, dev, gen)
seq = shortest_rotation_sequence(q_a, q_b, 30.0, max_depth=10)
deltas = _deltas(30.0, dev)
ai = {n: i for i, n in enumerate(ACTION_NAMES)}
q = q_a.unsqueeze(0)
for s in seq:
    q = quat_normalize(quat_mul(deltas[ai[s] : ai[s] + 1], q))
err = quat_error_magnitude(q, q_b.unsqueeze(0)).item()
assert err < math.radians(3.0), f"round-trip error {math.degrees(err):.1f}°"
print(f"PASS: round-trip {len(seq)} steps, error={math.degrees(err):.2f}°")

print("\nAll tests passed.")
app_launcher.app.close()
