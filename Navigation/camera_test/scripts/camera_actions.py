"""
Camera action system (Step 3): action definitions and execution.

This module defines:
1. Action types: what actions the camera can take (MOVE_FORWARD, TURN_YAW, etc.)
2. Action representation: how actions are encoded (as dictionaries)
3. Action executor: how actions are applied to a CameraController

Design philosophy:
- Actions are RELATIVE to the camera's current pose (not absolute)
- Actions are PRIMITIVE (one action = one simple motion)
- Actions are PARAMETERIZED (e.g., MOVE_FORWARD with distance=1.0)
- Actions are COMPOSABLE (you can chain multiple actions)

Example:
    action = {"type": "MOVE_FORWARD", "distance": 1.0}
    executor.apply(controller, action)  # Moves camera forward 1 meter

Future: This will be the interface that VLM high-level actions map to.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Union

from .camera_controller import CameraController

# Action type constants
ActionType = Literal[
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_RIGHT",
    "MOVE_LEFT",
    "MOVE_UP",
    "MOVE_DOWN",
    "TURN_YAW",
    "TURN_PITCH",
    "TURN_ROLL",
    "NO_OP",  # Do nothing (useful for initial state)
]

# Action dictionary structure:
# {
#     "type": ActionType,
#     "distance": float (for MOVE_*),
#     "angle": float (for TURN_*),
# }
ActionDict = Dict[str, Union[str, float]]


class ActionExecutor:
    """
    Executes actions on a CameraController.

    This is the bridge between high-level action commands and low-level pose updates.
    """

    @staticmethod
    def apply(controller: CameraController, action: ActionDict) -> None:
        """
        Apply a single action to the camera controller.

        Args:
            controller: The CameraController to update
            action: Action dictionary with "type" and parameters

        Raises:
            ValueError: If action type is unknown or parameters are invalid
        """
        action_type = action.get("type", "NO_OP")

        if action_type == "NO_OP":
            # Do nothing (useful for initial state)
            return

        elif action_type == "MOVE_FORWARD":
            distance = action.get("distance", 0.0)
            if distance < 0:
                raise ValueError("MOVE_FORWARD distance must be >= 0")
            controller.move_forward(distance)

        elif action_type == "MOVE_BACKWARD":
            distance = action.get("distance", 0.0)
            if distance < 0:
                raise ValueError("MOVE_BACKWARD distance must be >= 0")
            controller.move_forward(-distance)  # Negative forward = backward

        elif action_type == "MOVE_RIGHT":
            distance = action.get("distance", 0.0)
            if distance < 0:
                raise ValueError("MOVE_RIGHT distance must be >= 0")
            controller.move_right(distance)

        elif action_type == "MOVE_LEFT":
            distance = action.get("distance", 0.0)
            if distance < 0:
                raise ValueError("MOVE_LEFT distance must be >= 0")
            controller.move_right(-distance)  # Negative right = left

        elif action_type == "MOVE_UP":
            distance = action.get("distance", 0.0)
            if distance < 0:
                raise ValueError("MOVE_UP distance must be >= 0")
            controller.move_up(distance)

        elif action_type == "MOVE_DOWN":
            distance = action.get("distance", 0.0)
            if distance < 0:
                raise ValueError("MOVE_DOWN distance must be >= 0")
            controller.move_up(-distance)  # Negative up = down

        elif action_type == "TURN_YAW":
            angle = action.get("angle", 0.0)
            controller.turn_yaw(angle)

        elif action_type == "TURN_PITCH":
            angle = action.get("angle", 0.0)
            controller.turn_pitch(angle)

        elif action_type == "TURN_ROLL":
            angle = action.get("angle", 0.0)
            controller.turn_roll(angle)

        else:
            raise ValueError(f"Unknown action type: {action_type}")

    @staticmethod
    def apply_sequence(controller: CameraController, actions: list[ActionDict]) -> None:
        """
        Apply a sequence of actions in order.

        Args:
            controller: The CameraController to update
            actions: List of action dictionaries
        """
        for action in actions:
            ActionExecutor.apply(controller, action)


# Convenience functions for creating common actions
def move_forward(distance: float) -> ActionDict:
    """Create a MOVE_FORWARD action."""
    return {"type": "MOVE_FORWARD", "distance": distance}


def move_backward(distance: float) -> ActionDict:
    """Create a MOVE_BACKWARD action."""
    return {"type": "MOVE_BACKWARD", "distance": distance}


def move_right(distance: float) -> ActionDict:
    """Create a MOVE_RIGHT action."""
    return {"type": "MOVE_RIGHT", "distance": distance}


def move_left(distance: float) -> ActionDict:
    """Create a MOVE_LEFT action."""
    return {"type": "MOVE_LEFT", "distance": distance}


def move_up(distance: float) -> ActionDict:
    """Create a MOVE_UP action."""
    return {"type": "MOVE_UP", "distance": distance}


def move_down(distance: float) -> ActionDict:
    """Create a MOVE_DOWN action."""
    return {"type": "MOVE_DOWN", "distance": distance}


def turn_yaw(angle: float) -> ActionDict:
    """Create a TURN_YAW action (positive = counter-clockwise)."""
    return {"type": "TURN_YAW", "angle": angle}


def turn_pitch(angle: float) -> ActionDict:
    """Create a TURN_PITCH action (positive = look up)."""
    return {"type": "TURN_PITCH", "angle": angle}


def turn_roll(angle: float) -> ActionDict:
    """Create a TURN_ROLL action."""
    return {"type": "TURN_ROLL", "angle": angle}


def no_op() -> ActionDict:
    """Create a NO_OP action (do nothing)."""
    return {"type": "NO_OP"}

