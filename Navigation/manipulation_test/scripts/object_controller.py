"""
Object pose representation and relative manipulation primitives.

Similar to CameraController, but for objects:
- ObjectPose: (x, y, z, rx, ry, rz) in world coordinates
- ObjectController: maintains a pose and applies relative move/rotate commands
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ObjectPose:
    """Object pose in world coordinates.
    
    - x, y, z: position in world (meters)
    - rx, ry, rz: rotation around X, Y, Z axes (degrees, Euler angles)
    """
    x: float
    y: float
    z: float
    rx: float = 0.0  # degrees
    ry: float = 0.0  # degrees
    rz: float = 0.0  # degrees
    
    def as_tuple(self) -> Tuple[float, float, float, float, float, float]:
        """Return pose as a 6-tuple for logging/debugging."""
        return (self.x, self.y, self.z, self.rx, self.ry, self.rz)


class ObjectController:
    """Maintain an object pose and apply relative movements/rotations."""
    
    def __init__(self, pose: ObjectPose) -> None:
        self.pose = pose
    
    # --- Relative position changes (in world frame) ---
    
    def move_right(self, distance: float) -> None:
        """Move right along +Y axis (world frame)."""
        self.pose.y += distance
    
    def move_left(self, distance: float) -> None:
        """Move left along -Y axis (world frame)."""
        self.pose.y -= distance
    
    def move_forward(self, distance: float) -> None:
        """Move forward along +X axis (world frame)."""
        self.pose.x += distance
    
    def move_backward(self, distance: float) -> None:
        """Move backward along -X axis (world frame)."""
        self.pose.x -= distance
    
    def move_up(self, distance: float) -> None:
        """Move up along +Z axis (world frame)."""
        self.pose.z += distance
    
    def move_down(self, distance: float) -> None:
        """Move down along -Z axis (world frame)."""
        self.pose.z -= distance
    
    # --- Relative rotations ---
    
    def rotate_x(self, angle_deg: float) -> None:
        """Rotate around X axis."""
        self.pose.rx += angle_deg
    
    def rotate_y(self, angle_deg: float) -> None:
        """Rotate around Y axis."""
        self.pose.ry += angle_deg
    
    def rotate_z(self, angle_deg: float) -> None:
        """Rotate around Z axis."""
        self.pose.rz += angle_deg

