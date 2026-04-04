"""Constants for the Mental Rotation task."""

import torch

# Scene geometry
OBJECT_CENTER = (0.0, 0.0, 0.5)
CAMERA_EYE = (-3.0, 0.0, 0.5)

# Action lookup tables — indices match action_set:
# ["noop", "turntable+", "turntable-", "tilt+", "tilt-", "roll+", "roll-", "done"]
# turntable → Z (vertical), tilt → Y (horizontal), roll → X (line of sight)
AXES = torch.tensor([
    [0, 0, 1],  # 0: noop (unit vector; sign=0 → identity)
    [0, 0, 1], [0, 0, 1],  # 1: turntable+, 2: turntable-
    [0, 1, 0], [0, 1, 0],  # 3: tilt+, 4: tilt-
    [1, 0, 0], [1, 0, 0],  # 5: roll+, 6: roll-
    [0, 0, 1],  # 7: done (sign=0 → identity)
], dtype=torch.float32)

SIGNS = torch.tensor([0, 1, -1, 1, -1, 1, -1, 0], dtype=torch.float32)

DONE_IDX = 7
