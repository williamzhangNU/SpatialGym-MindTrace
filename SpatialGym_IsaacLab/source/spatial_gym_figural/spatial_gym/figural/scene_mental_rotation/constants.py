"""Constants for the Scene Mental Rotation task."""

import torch

# Scene geometry — object cluster center and camera position
OBJECT_CENTER = (0.0, 0.0, 0.3)
CAMERA_EYE = (3.0, 3.0, 3.5)

# Action lookup tables — indices match action_set:
# ["noop", "+x", "-x", "+y", "-y", "+z", "-z", "done"]
AXES = torch.tensor([
    [1, 0, 0],  # 0: noop (unit vector; sign=0 → identity)
    [1, 0, 0], [1, 0, 0],  # 1: +x, 2: -x
    [0, 1, 0], [0, 1, 0],  # 3: +y, 4: -y
    [0, 0, 1], [0, 0, 1],  # 5: +z, 6: -z
    [1, 0, 0],  # 7: done (sign=0 → identity)
], dtype=torch.float32)

SIGNS = torch.tensor([0, 1, -1, 1, -1, 1, -1, 0], dtype=torch.float32)

DONE_IDX = 7
