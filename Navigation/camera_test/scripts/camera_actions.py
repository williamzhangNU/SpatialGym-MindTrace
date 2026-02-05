"""
Camera action system (Step 3): action definitions and execution.

This module defines:
1. Action types: what actions the camera can take
2. Action representation: how actions are encoded (as dictionaries)
3. Action executor: how actions are applied to a CameraController

Action Categories:
- Position changes (translation): MOVE, MOVE_UP, MOVE_DOWN
- Orientation changes (rotation): TURN_LEFT, TURN_RIGHT, TURN_AROUND, LOOK_UP, LOOK_DOWN

Design philosophy:
- Actions are RELATIVE to the camera's current pose (not absolute)
- Actions are PRIMITIVE (one action = one simple motion)
- Actions use FIXED STEP SIZES with multipliers (e.g., move k steps, turn k*30°)
- Actions are COMPOSABLE (you can chain multiple actions)

Example:
    action = {"type": "MOVE", "steps": 2}  # Move forward 2 steps (2*0.5m = 1.0m)
    executor.apply(controller, action)

Future: This will be the interface that VLM high-level actions map to.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Union

from .camera_controller import CameraController

# Action type constants
ActionType = Literal[
    # Position changes (translation)
    "MOVE",           # Move forward along current facing direction
    "MOVE_UP",        # Move vertically up
    "MOVE_DOWN",      # Move vertically down
    # Orientation changes (rotation)
    "TURN_LEFT",      # Turn left (horizontal, default 30°)
    "TURN_RIGHT",     # Turn right (horizontal, default 30°)
    "TURN_AROUND",    # Turn 180° (turn around)
    "LOOK_UP",        # Look up (default 30°)
    "LOOK_DOWN",      # Look down (default 30°)
    # Utility
    "NO_OP",          # Do nothing (useful for initial state)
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

    # Default step sizes
    DEFAULT_MOVE_STEP = 0.5  # meters
    DEFAULT_ROTATION_STEP = 30.0  # degrees
    DEFAULT_VERTICAL_STEP = 0.3  # meters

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

        # ====================================================================
        # Position changes (translation)
        # ====================================================================
        elif action_type == "MOVE":
            # Move forward along current facing direction
            # Parameter: "steps" (int, default=1) - number of steps to move
            # Each step is DEFAULT_MOVE_STEP meters
            steps = action.get("steps", 1)
            if steps < 0:
                raise ValueError("MOVE steps must be >= 0")
            distance = steps * ActionExecutor.DEFAULT_MOVE_STEP
            controller.move_forward(distance)

        elif action_type == "MOVE_UP":
            # Move vertically up
            # Parameter: "steps" (int, default=1) - number of steps to move
            # Each step is DEFAULT_VERTICAL_STEP meters
            steps = action.get("steps", 1)
            if steps < 0:
                raise ValueError("MOVE_UP steps must be >= 0")
            distance = steps * ActionExecutor.DEFAULT_VERTICAL_STEP
            controller.move_up(distance)

        elif action_type == "MOVE_DOWN":
            # Move vertically down
            # Parameter: "steps" (int, default=1) - number of steps to move
            # Each step is DEFAULT_VERTICAL_STEP meters
            steps = action.get("steps", 1)
            if steps < 0:
                raise ValueError("MOVE_DOWN steps must be >= 0")
            distance = steps * ActionExecutor.DEFAULT_VERTICAL_STEP
            controller.move_up(-distance)  # Negative up = down

        # ====================================================================
        # Orientation changes (rotation)
        # ====================================================================
        elif action_type == "TURN_LEFT":
            # Turn left (horizontal rotation, counter-clockwise)
            # Parameter: "k" (int, default=1) - multiplier for DEFAULT_ROTATION_STEP
            # Angle = k * DEFAULT_ROTATION_STEP degrees
            k = action.get("k", 1)
            if k < 0:
                raise ValueError("TURN_LEFT k must be >= 0")
            angle = k * ActionExecutor.DEFAULT_ROTATION_STEP
            controller.turn_yaw(angle)

        elif action_type == "TURN_RIGHT":
            # Turn right (horizontal rotation, clockwise)
            # Parameter: "k" (int, default=1) - multiplier for DEFAULT_ROTATION_STEP
            # Angle = -k * DEFAULT_ROTATION_STEP degrees
            k = action.get("k", 1)
            if k < 0:
                raise ValueError("TURN_RIGHT k must be >= 0")
            angle = -k * ActionExecutor.DEFAULT_ROTATION_STEP
            controller.turn_yaw(angle)

        elif action_type == "TURN_AROUND":
            # Turn 180° (turn around)
            # No parameters needed
            controller.turn_yaw(180.0)

        elif action_type == "LOOK_UP":
            # Look up (pitch up)
            # Parameter: "k" (int, default=1) - multiplier for DEFAULT_ROTATION_STEP
            # Angle = k * DEFAULT_ROTATION_STEP degrees
            k = action.get("k", 1)
            if k < 0:
                raise ValueError("LOOK_UP k must be >= 0")
            angle = k * ActionExecutor.DEFAULT_ROTATION_STEP
            controller.turn_pitch(angle)

        elif action_type == "LOOK_DOWN":
            # Look down (pitch down)
            # Parameter: "k" (int, default=1) - multiplier for DEFAULT_ROTATION_STEP
            # Angle = -k * DEFAULT_ROTATION_STEP degrees
            k = action.get("k", 1)
            if k < 0:
                raise ValueError("LOOK_DOWN k must be >= 0")
            angle = -k * ActionExecutor.DEFAULT_ROTATION_STEP
            controller.turn_pitch(angle)

        # Legacy actions for RPY testing (direct angle parameters)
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

# Position changes (translation)
def move(steps: int = 1) -> ActionDict:
    """Create a MOVE action (move forward along current facing direction)."""
    return {"type": "MOVE", "steps": steps}


def move_up(steps: int = 1) -> ActionDict:
    """Create a MOVE_UP action (move vertically up)."""
    return {"type": "MOVE_UP", "steps": steps}


def move_down(steps: int = 1) -> ActionDict:
    """Create a MOVE_DOWN action (move vertically down)."""
    return {"type": "MOVE_DOWN", "steps": steps}


# Orientation changes (rotation)
def turn_left(k: int = 1) -> ActionDict:
    """Create a TURN_LEFT action (turn left k*30°)."""
    return {"type": "TURN_LEFT", "k": k}


def turn_right(k: int = 1) -> ActionDict:
    """Create a TURN_RIGHT action (turn right k*30°)."""
    return {"type": "TURN_RIGHT", "k": k}


def turn_around() -> ActionDict:
    """Create a TURN_AROUND action (turn 180°)."""
    return {"type": "TURN_AROUND"}


def look_up(k: int = 1) -> ActionDict:
    """Create a LOOK_UP action (look up k*30°)."""
    return {"type": "LOOK_UP", "k": k}


def look_down(k: int = 1) -> ActionDict:
    """Create a LOOK_DOWN action (look down k*30°)."""
    return {"type": "LOOK_DOWN", "k": k}


# Utility
def no_op() -> ActionDict:
    """Create a NO_OP action (do nothing)."""
    return {"type": "NO_OP"}


# Legacy functions for RPY testing (using direct angle parameters)
def turn_yaw(angle: float) -> ActionDict:
    """Create a TURN_YAW action (legacy, for RPY testing)."""
    return {"type": "TURN_YAW", "angle": angle}


def turn_pitch(angle: float) -> ActionDict:
    """Create a TURN_PITCH action (legacy, for RPY testing)."""
    return {"type": "TURN_PITCH", "angle": angle}


def turn_roll(angle: float) -> ActionDict:
    """Create a TURN_ROLL action (legacy, for RPY testing)."""
    return {"type": "TURN_ROLL", "angle": angle}

