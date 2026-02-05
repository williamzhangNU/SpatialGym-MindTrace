# RPY (Roll, Pitch, Yaw) Rotation Test - Expected Results

This directory contains images from RPY rotation tests. Each image tests a fundamental rotation primitive.

## Test Sequence

### Step 2_00: Baseline (Initial State)
**File**: `step2_00_00_baseline.png`
**Action**: `NO_OP` (no action, initial state)
**Expected**: Reference image showing the starting camera view at position (5.0, 5.0, 1.6) with yaw=-135°, pitch=0°, roll=0°

---

### Step 2_01: Yaw +45° (Turn Left)
**File**: `step2_01_01_yaw_plus_45.png`
**Action**: `TURN_YAW(45.0)` - Turn left 45° (counter-clockwise)
**Expected**: 
- Camera position unchanged (still at x=5.0, y=5.0, z=1.6)
- View rotated left by 45° compared to baseline
- You should see the scene from a different horizontal angle

---

### Step 2_02: Yaw -90° (Turn Right)
**File**: `step2_02_02_yaw_minus_90.png`
**Action**: `TURN_YAW(-90.0)` - Turn right 90° (clockwise) from previous
**Expected**:
- Camera position unchanged
- View rotated right by 90° from step 2_01
- Total yaw change from baseline: 45° - 90° = -45° (45° to the right)

---

### Step 2_03: Yaw Reset
**File**: `step2_03_03_yaw_reset.png`
**Action**: `TURN_YAW(45.0)` - Turn left 45° to reset
**Expected**:
- Camera position unchanged
- View should match step 2_01 (back to yaw = baseline + 45°)

---

### Step 2_04: Pitch +30° (Look Up)
**File**: `step2_04_04_pitch_plus_30.png`
**Action**: `TURN_PITCH(30.0)` - Look up 30°
**Expected**:
- Camera position unchanged
- View tilted upward by 30°
- You should see more of the ceiling/upper part of the scene
- Less of the floor

---

### Step 2_05: Pitch -60° (Look Down)
**File**: `step2_05_05_pitch_minus_60.png`
**Action**: `TURN_PITCH(-60.0)` - Look down 60° from previous
**Expected**:
- Camera position unchanged
- View tilted downward by 60° from step 2_04
- Total pitch: 30° - 60° = -30° (looking down)
- You should see more of the floor, less of the ceiling

---

### Step 2_06: Pitch Reset
**File**: `step2_06_06_pitch_reset.png`
**Action**: `TURN_PITCH(30.0)` - Look up 30° to reset
**Expected**:
- Camera position unchanged
- View should match step 2_04 (back to pitch = +30°)

---

### Step 2_07: Roll +15° (Tilt Right)
**File**: `step2_07_07_roll_plus_15.png`
**Action**: `TURN_ROLL(15.0)` - Tilt camera right by 15°
**Expected**:
- Camera position unchanged
- **Image should appear rotated/tipped** - the entire frame should be tilted clockwise
- This is different from yaw/pitch - the horizon line should be slanted
- Objects in the scene should appear tilted

---

### Step 2_08: Roll -30° (Tilt Left)
**File**: `step2_08_08_roll_minus_30.png`
**Action**: `TURN_ROLL(-30.0)` - Tilt camera left by 30° from previous
**Expected**:
- Camera position unchanged
- Image tilted counter-clockwise by 30° from step 2_07
- Total roll: 15° - 30° = -15° (tilted left)
- Horizon line should be slanted in the opposite direction from step 2_07

---

### Step 2_09: Roll Reset
**File**: `step2_09_09_roll_reset.png`
**Action**: `TURN_ROLL(15.0)` - Tilt right 15° to reset
**Expected**:
- Camera position unchanged
- View should match step 2_07 (back to roll = +15°)

---

## Verification Checklist

When reviewing the images, verify:

1. **Yaw (Steps 2_01-2_03)**:
   - [ ] Horizontal rotation (left/right) without position change
   - [ ] View changes horizontally but camera stays in same spot
   - [ ] Step 2_03 matches step 2_01 (reset works)

2. **Pitch (Steps 2_04-2_06)**:
   - [ ] Vertical rotation (up/down) without position change
   - [ ] More ceiling visible when looking up, more floor when looking down
   - [ ] Step 2_06 matches step 2_04 (reset works)

3. **Roll (Steps 2_07-2_09)**:
   - [ ] Image appears rotated/tilted (entire frame rotated)
   - [ ] Horizon line is slanted (not horizontal)
   - [ ] This is different from yaw/pitch - it's a camera tilt, not a view direction change
   - [ ] Step 2_09 matches step 2_07 (reset works)

4. **Position Consistency**:
   - [ ] Camera position (x, y, z) should be the same in ALL images
   - [ ] Only rotation changes, no translation

## Notes

- All rotations are **relative** to the camera's current orientation
- Yaw: Positive = counter-clockwise (left turn), Negative = clockwise (right turn)
- Pitch: Positive = look up, Negative = look down
- Roll: Positive = tilt right (clockwise), Negative = tilt left (counter-clockwise)
- Camera position never changes during RPY tests - only orientation changes

