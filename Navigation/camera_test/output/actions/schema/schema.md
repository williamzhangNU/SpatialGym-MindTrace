# Camera Action Schema - Implementation Documentation

## Overview

This document describes the camera action system implementation for SpatialGym Navigation. The system provides a set of primitive actions for camera control in 3D scenes, designed to be VLM-friendly and dataset-agnostic.

## Architecture

### Three-Layer Design

```
┌─────────────────────────────────────────┐
│ Layer 1: Action Definition              │
│   - ActionDict: {"type": "MOVE", ...}   │
│   - ActionExecutor: Executes actions    │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ Layer 2: Camera Controller (Pure Math)  │
│   - CameraPose: (x, y, z, yaw, pitch)   │
│   - CameraController: Maintains pose    │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ Layer 3: Isaac Sim Integration          │
│   - CameraPose → (eye, target)          │
│   - rep.modify.pose() → Camera update   │
└─────────────────────────────────────────┘
```

## Action Schema

### Action Categories

#### 1. Position Changes (Translation)

**MOVE** - Move forward along current facing direction
- Parameter: `steps` (int, default=1)
- Step size: 0.5 meters
- Example: `{"type": "MOVE", "steps": 2}` → moves forward 1.0m

**MOVE_UP** - Move vertically up
- Parameter: `steps` (int, default=1)
- Step size: 0.3 meters

**MOVE_DOWN** - Move vertically down
- Parameter: `steps` (int, default=1)
- Step size: 0.3 meters

#### 2. Orientation Changes (Rotation)

**TURN_LEFT** - Turn left (horizontal rotation)
- Parameter: `k` (int, default=1)
- Angle: k × 30° (counter-clockwise)
- Example: `{"type": "TURN_LEFT", "k": 3}` → turns left 90°

**TURN_RIGHT** - Turn right (horizontal rotation)
- Parameter: `k` (int, default=1)
- Angle: k × 30° (clockwise)

**TURN_AROUND** - Turn 180° (turn around)
- No parameters

**LOOK_UP** - Look up (vertical rotation)
- Parameter: `k` (int, default=1)
- Angle: k × 30° (upward)

**LOOK_DOWN** - Look down (vertical rotation)
- Parameter: `k` (int, default=1)
- Angle: k × 30° (downward)

## Design Principles

### 1. Relative Actions
All actions are **relative** to the camera's current pose, not absolute coordinates. This makes actions intuitive and VLM-friendly.

Example:
- Camera at yaw=0°: `MOVE` moves along +X
- Camera turns to yaw=90°: `MOVE` now moves along +Y (not +X)

### 2. Fixed Step Sizes
Actions use fixed step sizes with multipliers:
- Movement: 0.5m per step
- Rotation: 30° per unit (k)
- Vertical movement: 0.3m per step

This provides:
- Predictable behavior
- Easy parameterization (just specify steps/k)
- Natural for VLM to generate (e.g., "move 2 steps", "turn left 3 times")

### 3. Primitive Actions
Each action is a **primitive** (one simple motion). Complex behaviors are created by chaining actions.

Example of chaining:
```python
actions = [
    {"type": "TURN_LEFT", "k": 3},  # Turn left 90°
    {"type": "MOVE", "steps": 2},   # Move forward 1.0m
]
```

### 4. Composable
Actions can be chained to create complex navigation behaviors. The system maintains state between actions.

## Implementation Details

### Action Execution Flow

1. **Action Dictionary Created**:
   ```python
   action = {"type": "MOVE", "steps": 2}
   ```

2. **ActionExecutor.apply()**:
   - Validates action type and parameters
   - Calls appropriate CameraController method
   - Example: `controller.move_forward(2 * 0.5)` → moves 1.0m

3. **CameraController Updates Pose**:
   - Pure math operation
   - Updates `CameraPose` (x, y, z, yaw, pitch, roll)
   - No Isaac Sim interaction yet

4. **Isaac Sim Camera Update**:
   - `CameraPose` → forward vector → (eye, target)
   - `rep.modify.pose(position=eye, look_at=target)` → updates camera
   - Camera light rotation updated to follow camera direction

5. **Rendering**:
   - `rep.orchestrator.step()` → renders frame
   - RGB annotator captures image
   - Image saved to output directory

### Coordinate System

- **World Frame**: +X forward, +Z up (Isaac Sim convention)
- **Yaw**: Rotation around +Z axis (degrees)
  - 0° = looking along +X
  - 90° = looking along +Y
  - Positive = counter-clockwise (left turn)
- **Pitch**: Rotation around Y axis (degrees)
  - 0° = horizontal
  - Positive = look up
  - Negative = look down

### Lighting

The system includes:
- **DomeLight**: Base ambient lighting (intensity=1000.0)
- **DistantLight (Camera Light)**: Follows camera direction (intensity=10000.0)
  - Updates rotation to match camera yaw/pitch
  - Ensures good visibility from all camera angles

## Default Values

```python
DEFAULT_MOVE_STEP = 0.5      # meters
DEFAULT_ROTATION_STEP = 30.0  # degrees
DEFAULT_VERTICAL_STEP = 0.3  # meters
```

## Usage Example

```python
from camera_test.scripts.camera_actions import ActionExecutor, move, turn_left, look_up
from camera_test.scripts.camera_controller import CameraController, CameraPose

# Initialize
pose = CameraPose(x=0.0, y=0.0, z=1.6, yaw=0.0)
controller = CameraController(pose)
executor = ActionExecutor()

# Execute actions
executor.apply(controller, move(2))        # Move forward 1.0m
executor.apply(controller, turn_left(3))   # Turn left 90°
executor.apply(controller, move(2))        # Move forward 1.0m (now in +Y direction)
executor.apply(controller, look_up(1))     # Look up 30°
```

## File Structure

```
camera_test/
├── scripts/
│   ├── camera_controller.py      # CameraPose, CameraController (pure math)
│   ├── camera_actions.py         # Action definitions, ActionExecutor
│   ├── hssd_camera_move_demo.py  # Isaac Sim integration, rendering
│   └── hssd_scene_loader.py      # Scene loading utilities
├── tests/
│   ├── test_step3_rpy.py         # RPY rotation tests
│   └── test_step3_schema.py      # Schema action tests
└── output/
    └── actions/
        ├── rpy/                   # RPY test outputs
        └── schema/                # Schema test outputs
```

## Testing

### RPY Tests (`test_step3_rpy.py`)
Tests fundamental rotations:
- TURN_YAW (horizontal rotation)
- TURN_PITCH (vertical rotation)
- TURN_ROLL (camera tilt - not currently supported in rendering)

### Schema Tests (`test_step3_schema.py`)
Tests all schema actions:
- Position changes: MOVE, MOVE_UP, MOVE_DOWN
- Orientation changes: TURN_LEFT, TURN_RIGHT, TURN_AROUND, LOOK_UP, LOOK_DOWN
- Combined actions: turn + move (verifies relative motion)

## Future Extensions

Potential additions (not yet implemented):
- Boundary constraints (prevent camera from moving outside scene)
- Configurable camera parameters (resolution, FOV, etc.)
- Trajectory logging (record camera path)
- Gym-style wrapper (for VLM integration)

## Notes

- **Roll (camera tilt)**: Not currently supported in rendering (Isaac Sim `look_at` doesn't support roll)
- **Dataset-agnostic**: Core functionality works with any USD-formatted scene
- **VLM-ready**: Action format is designed to be easy for VLM to generate

