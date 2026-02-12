"""
Camera planning for manipulation visualization.

This module provides functions to intelligently position cameras for
rendering object manipulation, considering:
- Room boundaries (from rooms.json)
- Occlusion detection (raycast)
- Optimal viewing angles
"""

import json
import math
from typing import Dict, List, Optional, Tuple

# Note: pxr imports should be done inside functions after SimulationApp is created


def load_rooms_json(rooms_json_path: str) -> List[Dict]:
    """Load rooms.json file and return list of room polygons."""
    try:
        with open(rooms_json_path, "r") as f:
            rooms = json.load(f)
        return rooms
    except Exception as e:
        print(f"Warning: Could not load rooms.json: {e}")
        return []


def point_in_polygon(point: Tuple[float, float], polygon: List[List[float]]) -> bool:
    """
    Check if a 2D point is inside a polygon using ray casting algorithm.
    
    Args:
        point: (x, y) coordinates
        polygon: List of [x, y] vertices defining the polygon
        
    Returns:
        True if point is inside polygon, False otherwise
    """
    x, y = point
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside


def find_object_room(
    object_pos,
    rooms: List[Dict],
    z_tolerance: float = 0.5
) -> Optional[Dict]:
    """
    Find which room contains the object.
    
    Args:
        object_pos: World position of the object (x, y, z)
        rooms: List of room dictionaries with 'polygon' and 'room_type'
        z_tolerance: Z-axis tolerance (rooms are 2D polygons, objects have Z)
        
    Returns:
        Room dictionary if found, None otherwise
    """
    obj_x, obj_y = object_pos[0], object_pos[1]
    
    for room in rooms:
        polygon = room.get("polygon", [])
        if polygon and point_in_polygon((obj_x, obj_y), polygon):
            return room
    
    return None


def sample_camera_positions(
    object_pos,
    room_polygon: Optional[List[List[float]]] = None,
    num_samples: int = 8,
    min_distance: float = 1.0,
    max_distance: float = 3.0,
    height_range: Tuple[float, float] = (0.5, 1.5),
    object_size: float = 0.5
):
    """
    Sample candidate camera positions around an object.
    
    Args:
        object_pos: World position of the object
        room_polygon: Optional 2D polygon defining room boundaries
        num_samples: Number of candidate positions to sample
        min_distance: Minimum distance from object
        max_distance: Maximum distance from object
        height_range: (min_z, max_z) for camera height
        object_size: Size of the object (for better height calculation)
        
    Returns:
        List of candidate camera positions (world coordinates)
    """
    from pxr import Gf
    
    candidates = []
    obj_x, obj_y, obj_z = object_pos[0], object_pos[1], object_pos[2]
    
    # Sample positions in a circle around the object
    for i in range(num_samples):
        angle = 2 * math.pi * i / num_samples
        distance = (min_distance + max_distance) / 2  # Use middle distance
        
        # Calculate position in X-Y plane
        cam_x = obj_x + distance * math.cos(angle)
        cam_y = obj_y + distance * math.sin(angle)
        
        # Sample different heights - prefer slightly elevated angles for better framing
        # For larger objects, use higher camera to see more
        base_height = max(0.3, object_size * 0.3)  # At least 0.3m, or 30% of object size
        for height_offset in [base_height, base_height + 0.3, base_height + 0.6]:
            cam_z = obj_z + height_offset
            
            # Check if position is within room boundaries (if provided)
            if room_polygon:
                if not point_in_polygon((cam_x, cam_y), room_polygon):
                    continue  # Skip positions outside room
            
            # Check height range
            if cam_z < height_range[0] or cam_z > height_range[1]:
                continue
            
            candidates.append(Gf.Vec3d(cam_x, cam_y, cam_z))
    
    # If no candidates found (e.g., all outside room), use simple offset
    if not candidates:
        # Fallback: use simple offset positions
        for offset in [(1.5, 1.5, 0.8), (-1.5, 1.5, 0.8), (1.5, -1.5, 0.8), (-1.5, -1.5, 0.8)]:
            candidates.append(Gf.Vec3d(
                obj_x + offset[0],
                obj_y + offset[1],
                obj_z + offset[2]
            ))
    
    return candidates


def check_occlusion_raycast(
    camera_pos,
    object_pos,
    stage,
    max_distance: float = 10.0
) -> Tuple[bool, Optional[str]]:
    """
    Check if there's occlusion between camera and object using raycast.
    
    Args:
        camera_pos: Camera world position
        object_pos: Object world position
        stage: USD stage
        max_distance: Maximum raycast distance
        
    Returns:
        (is_occluded, hit_prim_path) - True if occluded, and path of blocking prim
    """
    try:
        import omni.physx
        
        # Calculate ray direction
        direction = object_pos - camera_pos
        distance = direction.GetLength()
        if distance > max_distance:
            return True, None  # Too far
        
        direction.Normalize()
        
        # Perform raycast
        # Note: This is a simplified check - full implementation would use
        # omni.physx.get_physx_interface().raycast() or similar
        # For now, we'll do a simple distance check and return False (no occlusion)
        # TODO: Implement proper raycast using Isaac Sim physics interface
        
        return False, None
        
    except Exception as e:
        print(f"Warning: Raycast check failed: {e}")
        return False, None


def compute_camera_orientation(
    camera_pos,
    look_at
):
    """
    Compute camera orientation quaternion to look at target.
    
    Args:
        camera_pos: Camera world position (Gf.Vec3d)
        look_at: Target world position to look at (Gf.Vec3d)
        
    Returns:
        Quaternion representing camera orientation (Gf.Quatf)
    """
    from pxr import Gf
    
    direction = look_at - camera_pos
    direction.Normalize()
    
    up = Gf.Vec3d(0, 0, 1)
    right = Gf.Cross(direction, up)
    
    # If direction is parallel to up vector, use different up
    if right.GetLength() < 0.001:
        up = Gf.Vec3d(0, 1, 0)
        right = Gf.Cross(direction, up)
    
    right.Normalize()
    up = Gf.Cross(right, direction)
    up.Normalize()
    
    # Build rotation matrix
    rot_matrix = Gf.Matrix4d()
    rot_matrix.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0))
    rot_matrix.SetRow(1, Gf.Vec4d(up[0], up[1], up[2], 0))
    rot_matrix.SetRow(2, Gf.Vec4d(-direction[0], -direction[1], -direction[2], 0))
    rot_matrix.SetRow(3, Gf.Vec4d(0, 0, 0, 1))
    
    # Extract quaternion
    quat = rot_matrix.ExtractRotation().GetQuat()
    quatf = Gf.Quatf(quat.GetReal(), quat.GetImaginary()[0], quat.GetImaginary()[1], quat.GetImaginary()[2])
    
    return quatf


def select_best_camera_pose(
    object_pos,
    rooms_json_path: Optional[str] = None,
    stage=None,
    prefer_distance: float = 2.0,
    object_size: float = 0.5
):
    """
    Select the best camera position and orientation for viewing an object.
    
    Args:
        object_pos: World position of the object (Gf.Vec3d)
        rooms_json_path: Optional path to rooms.json file
        stage: Optional USD stage for occlusion checking
        prefer_distance: Preferred distance from object
        object_size: Size of the object (for better framing)
        
    Returns:
        (camera_position: Gf.Vec3d, camera_orientation_quat: Gf.Quatf)
    """
    from pxr import Gf
    
    # Load rooms if available
    rooms = []
    room_polygon = None
    if rooms_json_path:
        rooms = load_rooms_json(rooms_json_path)
        object_room = find_object_room(object_pos, rooms)
        if object_room:
            room_polygon = object_room.get("polygon")
            print(f"  Object is in room: {object_room.get('room_type', 'unknown')}")
    
    # Sample candidate positions (adjust range based on preferred distance)
    min_dist = max(0.8, prefer_distance * 0.5)  # At least 0.8m, or 50% of preferred
    max_dist = prefer_distance * 1.5  # Up to 150% of preferred
    candidates = sample_camera_positions(
        object_pos,
        room_polygon=room_polygon,
        num_samples=12,
        min_distance=min_dist,
        max_distance=max_dist,
        object_size=object_size
    )
    
    # Score and select best candidate
    best_pos = None
    best_score = -1.0
    
    for cam_pos in candidates:
        # Score based on distance (prefer preferred distance)
        distance = (cam_pos - object_pos).GetLength()
        distance_score = 1.0 / (1.0 + abs(distance - prefer_distance))
        
        # Score based on viewing angle - prefer slightly elevated angle for better framing
        # Calculate angle from horizontal (0 = horizontal, positive = looking down)
        height_diff = cam_pos[2] - object_pos[2]
        horizontal_dist = math.sqrt((cam_pos[0] - object_pos[0])**2 + (cam_pos[1] - object_pos[1])**2)
        if horizontal_dist > 0.001:
            view_angle = math.atan2(height_diff, horizontal_dist)  # in radians
            # Prefer angle between 10-30 degrees (slightly looking down)
            ideal_angle = math.radians(20)  # 20 degrees
            angle_score = 1.0 / (1.0 + abs(view_angle - ideal_angle) * 2.0)
        else:
            angle_score = 0.5  # Neutral if too close
        
        # Check occlusion (if stage provided)
        is_occluded = False
        if stage:
            is_occluded, _ = check_occlusion_raycast(cam_pos, object_pos, stage)
        
        if is_occluded:
            continue  # Skip occluded positions
        
        # Combined score (distance + viewing angle)
        score = distance_score * 0.6 + angle_score * 0.4
        
        if score > best_score:
            best_score = score
            best_pos = cam_pos
    
    # Fallback to simple offset if no good candidate
    if best_pos is None:
        # Use a better default: slightly elevated, at preferred distance
        best_pos = Gf.Vec3d(
            object_pos[0] + prefer_distance * 0.7,  # 45 degree angle in X-Y
            object_pos[1] + prefer_distance * 0.7,
            object_pos[2] + prefer_distance * 0.3  # Slightly elevated
        )
        print("  Warning: Using fallback camera position")
    
    # Compute orientation
    orientation = compute_camera_orientation(best_pos, object_pos)
    
    return best_pos, orientation

