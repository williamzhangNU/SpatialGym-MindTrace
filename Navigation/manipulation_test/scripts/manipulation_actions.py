"""
Manipulation action system: action definitions and execution.

Similar to camera_actions.py, but for object manipulation:
- Action types: MOVE_RIGHT, MOVE_LEFT, MOVE_FORWARD, MOVE_BACKWARD, MOVE_UP, MOVE_DOWN
- Action representation: dictionaries with "type" and parameters
- Action executor: applies actions to ObjectController

Design philosophy:
- Actions are RELATIVE to the object's current pose (not absolute)
- Actions are PRIMITIVE (one action = one simple motion)
- Actions use FIXED STEP SIZES with multipliers
"""

from __future__ import annotations

from typing import Dict, Literal, Union

from .object_controller import ObjectController

# Action type constants
ManipulationActionType = Literal[
    # Position changes (translation in world frame)
    "MOVE_RIGHT",      # Move right (+Y)
    "MOVE_LEFT",       # Move left (-Y)
    "MOVE_FORWARD",    # Move forward (+X)
    "MOVE_BACKWARD",   # Move backward (-X)
    "MOVE_UP",         # Move up (+Z)
    "MOVE_DOWN",       # Move down (-Z)
    # Rotation changes
    "ROTATE_X",        # Rotate around X axis
    "ROTATE_Y",        # Rotate around Y axis
    "ROTATE_Z",        # Rotate around Z axis
    # Utility
    "NO_OP",           # Do nothing
]

# Action dictionary structure:
# {
#     "type": ManipulationActionType,
#     "distance": float (for MOVE_*),
#     "angle": float (for ROTATE_*),
# }
ManipulationActionDict = Dict[str, Union[str, float]]


class ManipulationActionExecutor:
    """Executes manipulation actions on an ObjectController."""
    
    # Default step sizes
    DEFAULT_MOVE_STEP = 0.2  # meters (smaller than camera for fine control)
    DEFAULT_ROTATION_STEP = 15.0  # degrees
    
    @staticmethod
    def apply(controller: ObjectController, action: ManipulationActionDict) -> None:
        """
        Apply a single action to the object controller.
        
        Args:
            controller: The ObjectController to update
            action: Action dictionary with "type" and parameters
        """
        action_type = action.get("type", "NO_OP")
        
        if action_type == "NO_OP":
            return
        
        # Position changes
        elif action_type == "MOVE_RIGHT":
            distance = action.get("distance", ManipulationActionExecutor.DEFAULT_MOVE_STEP)
            controller.move_right(distance)
        
        elif action_type == "MOVE_LEFT":
            distance = action.get("distance", ManipulationActionExecutor.DEFAULT_MOVE_STEP)
            controller.move_left(distance)
        
        elif action_type == "MOVE_FORWARD":
            distance = action.get("distance", ManipulationActionExecutor.DEFAULT_MOVE_STEP)
            controller.move_forward(distance)
        
        elif action_type == "MOVE_BACKWARD":
            distance = action.get("distance", ManipulationActionExecutor.DEFAULT_MOVE_STEP)
            controller.move_backward(distance)
        
        elif action_type == "MOVE_UP":
            distance = action.get("distance", ManipulationActionExecutor.DEFAULT_MOVE_STEP)
            controller.move_up(distance)
        
        elif action_type == "MOVE_DOWN":
            distance = action.get("distance", ManipulationActionExecutor.DEFAULT_MOVE_STEP)
            controller.move_down(distance)
        
        # Rotations
        elif action_type == "ROTATE_X":
            angle = action.get("angle", ManipulationActionExecutor.DEFAULT_ROTATION_STEP)
            controller.rotate_x(angle)
        
        elif action_type == "ROTATE_Y":
            angle = action.get("angle", ManipulationActionExecutor.DEFAULT_ROTATION_STEP)
            controller.rotate_y(angle)
        
        elif action_type == "ROTATE_Z":
            angle = action.get("angle", ManipulationActionExecutor.DEFAULT_ROTATION_STEP)
            controller.rotate_z(angle)
        
        else:
            raise ValueError(f"Unknown action type: {action_type}")


# Convenience functions for creating actions (similar to camera_actions.py)

def move_right(distance: float = None) -> ManipulationActionDict:
    """Create a MOVE_RIGHT action."""
    if distance is None:
        return {"type": "MOVE_RIGHT"}
    return {"type": "MOVE_RIGHT", "distance": distance}


def move_left(distance: float = None) -> ManipulationActionDict:
    """Create a MOVE_LEFT action."""
    if distance is None:
        return {"type": "MOVE_LEFT"}
    return {"type": "MOVE_LEFT", "distance": distance}


def move_forward(distance: float = None) -> ManipulationActionDict:
    """Create a MOVE_FORWARD action."""
    if distance is None:
        return {"type": "MOVE_FORWARD"}
    return {"type": "MOVE_FORWARD", "distance": distance}


def move_backward(distance: float = None) -> ManipulationActionDict:
    """Create a MOVE_BACKWARD action."""
    if distance is None:
        return {"type": "MOVE_BACKWARD"}
    return {"type": "MOVE_BACKWARD", "distance": distance}


def move_up(distance: float = None) -> ManipulationActionDict:
    """Create a MOVE_UP action."""
    if distance is None:
        return {"type": "MOVE_UP"}
    return {"type": "MOVE_UP", "distance": distance}


def move_down(distance: float = None) -> ManipulationActionDict:
    """Create a MOVE_DOWN action."""
    if distance is None:
        return {"type": "MOVE_DOWN"}
    return {"type": "MOVE_DOWN", "distance": distance}


def rotate_x(angle: float = None) -> ManipulationActionDict:
    """Create a ROTATE_X action."""
    if angle is None:
        return {"type": "ROTATE_X"}
    return {"type": "ROTATE_X", "angle": angle}


def rotate_y(angle: float = None) -> ManipulationActionDict:
    """Create a ROTATE_Y action."""
    if angle is None:
        return {"type": "ROTATE_Y"}
    return {"type": "ROTATE_Y", "angle": angle}


def rotate_z(angle: float = None) -> ManipulationActionDict:
    """Create a ROTATE_Z action."""
    if angle is None:
        return {"type": "ROTATE_Z"}
    return {"type": "ROTATE_Z", "angle": angle}


def no_op() -> ManipulationActionDict:
    """Create a NO_OP action."""
    return {"type": "NO_OP"}

