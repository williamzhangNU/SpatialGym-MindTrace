"""
Basic camera pose representation and relative motion primitives (Step 3).

This module is *pure math* (no Isaac Sim imports). It defines:
- CameraPose: (x, y, z, yaw, pitch, roll) in world coordinates
- CameraController: maintains a pose and applies relative move/turn commands

Later we will hook this into Isaac Sim cameras.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin
from typing import Tuple


@dataclass
class CameraPose:
    """Simple world-frame camera pose.

    All angles are in degrees.
    - x, y, z: position in world (meters)
    - yaw: rotation around +Z (heading), 0° means looking along +X
    - pitch: rotation around +Y (looking up/down)
    - roll: rotation around +X (tilt)
    """

    x: float
    y: float
    z: float
    yaw: float   # degrees
    pitch: float = 0.0  # degrees
    roll: float = 0.0   # degrees

    def as_tuple(self) -> Tuple[float, float, float, float, float, float]:
        """Return pose as a 6-tuple for logging/debugging."""
        return (self.x, self.y, self.z, self.yaw, self.pitch, self.roll)


class CameraController:
    """Maintain a camera pose and apply relative movements/rotations."""

    def __init__(self, pose: CameraPose) -> None:
        self.pose = pose

    # --- Relative motion primitives in the camera's local frame ---

    def move_forward(self, distance: float) -> None:
        """Move forward along the camera's current yaw direction."""
        yaw_rad = radians(self.pose.yaw)
        dx = distance * cos(yaw_rad)
        dy = distance * sin(yaw_rad)
        self.pose.x += dx
        self.pose.y += dy

    def move_right(self, distance: float) -> None:
        """Strafe right relative to the camera's current yaw direction."""
        yaw_rad = radians(self.pose.yaw)
        # Right is +90° rotated from forward
        dx = distance * cos(yaw_rad + radians(90.0))
        dy = distance * sin(yaw_rad + radians(90.0))
        self.pose.x += dx
        self.pose.y += dy

    def move_up(self, distance: float) -> None:
        """Move vertically in world coordinates."""
        self.pose.z += distance

    # --- Rotations ---

    def turn_yaw(self, delta_deg: float) -> None:
        """Rotate around +Z (heading). Positive is counter-clockwise."""
        self.pose.yaw += delta_deg

    def turn_pitch(self, delta_deg: float) -> None:
        """Rotate camera pitch (look up/down)."""
        self.pose.pitch += delta_deg

    def turn_roll(self, delta_deg: float) -> None:
        """Rotate camera roll (tilt)."""
        self.pose.roll += delta_deg


