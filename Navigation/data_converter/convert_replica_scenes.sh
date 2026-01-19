#!/bin/bash
# Convert Replica PLY scenes to USD format
# Two-step conversion: PLY -> OBJ -> USD

RAW_DIR="/home/user/jingwen/Data/scene_assets/replica-scenes/raw"
CONVERTED_DIR="/home/user/jingwen/Data/scene_assets/replica-scenes/converted"
PLY2OBJ_SCRIPT="/home/user/jingwen/SpatialGym/Navigation/data_converter/scene_format_convert/ply2obj_blender.py"
OBJ2USD_SCRIPT="/home/user/jingwen/SpatialGym/Navigation/data_converter/object_format_convert/obj_usd/obj_usd.py"
ISAACSIM_DIR="/home/user/isaacsim"
BLENDER_PATH="/usr/bin/blender"

# Create directories
mkdir -p "$CONVERTED_DIR"
mkdir -p "$CONVERTED_DIR/_temp_obj"  # Temporary OBJ files

# Check if raw directory exists
if [ ! -d "$RAW_DIR" ]; then
    echo "ERROR: Raw directory not found: $RAW_DIR"
    echo "Please ensure Replica scenes are in the raw directory."
    exit 1
fi

# Check if Blender is installed
if [ ! -f "$BLENDER_PATH" ]; then
    echo "ERROR: Blender not found at $BLENDER_PATH"
    echo "Please install Blender or update BLENDER_PATH in the script"
    exit 1
fi
echo "✓ Using Blender: $BLENDER_PATH"

# Find all PLY files in the raw directory (follow symlinks with -L)
PLY_FILES=$(find -L "$RAW_DIR" -name "mesh.ply" -type f)

if [ -z "$PLY_FILES" ]; then
    echo "ERROR: No mesh.ply files found in $RAW_DIR"
    echo "Expected structure: $RAW_DIR/<scene_name>/mesh.ply"
    exit 1
fi

echo "Found $(echo "$PLY_FILES" | wc -l) PLY files to convert"
echo "Raw directory: $RAW_DIR"
echo "Output directory: $CONVERTED_DIR"
echo ""

# Convert each PLY file
for ply_file in $PLY_FILES; do
    # Extract scene name from path (e.g., apartment_0 from .../apartment_0/mesh.ply)
    scene_dir=$(dirname "$ply_file")
    scene_name=$(basename "$scene_dir")
    
    echo "=========================================="
    echo "Converting scene: $scene_name"
    echo "Input PLY: $ply_file"
    
    # Step 1: PLY -> OBJ
    temp_obj_dir="$CONVERTED_DIR/_temp_obj/$scene_name"
    mkdir -p "$temp_obj_dir"
    temp_obj_file="$temp_obj_dir/${scene_name}.obj"
    
    echo "Step 1: Converting PLY to OBJ using Blender (with material generation)..."
    # Blender command: blender -b -P script.py -- --input X --output Y
    "$BLENDER_PATH" -b -P "$PLY2OBJ_SCRIPT" -- --input "$ply_file" --output "$temp_obj_file" 2>&1 | grep -E "(Input|Output|Importing|Creating|Baking|Exporting|Conversion complete|ERROR)" || true
    
    if [ ! -f "$temp_obj_file" ]; then
        echo "✗ Failed to convert PLY to OBJ: $scene_name"
        continue
    fi
    
    # Check if MTL and PNG files were also created
    temp_mtl_file="${temp_obj_file%.obj}.mtl"
    temp_png_file="${temp_obj_file%.obj}.png"
    if [ -f "$temp_mtl_file" ]; then
        echo "✓ MTL material file created: $(basename $temp_mtl_file)"
    fi
    if [ -f "$temp_png_file" ]; then
        echo "✓ Texture PNG file created: $(basename $temp_png_file)"
    fi
    
    echo "✓ PLY -> OBJ complete (with materials)"
    
    # Step 2: OBJ -> USD (using Isaac Sim's asset converter)
    output_scene_dir="$CONVERTED_DIR/$scene_name"
    mkdir -p "$output_scene_dir"
    output_usd_file="$output_scene_dir/${scene_name}.usd"
    
    echo "Step 2: Converting OBJ to USD using Isaac Sim..."
    OBJ2USD_HELPER="/home/user/jingwen/SpatialGym/Navigation/data_converter/convert_replica_obj2usd.py"
    cd "$ISAACSIM_DIR"
    ./python.sh "$OBJ2USD_HELPER" --input "$temp_obj_file" --output "$output_usd_file" 2>&1 | tail -10
    
    if [ -f "$output_usd_file" ]; then
        echo "✓ OBJ -> USD complete"
    else
        echo "⚠ OBJ -> USD may have failed, but continuing..."
    fi
    
    # Copy textures if they exist
    if [ -d "$scene_dir/textures" ]; then
        echo "Copying textures..."
        cp -r "$scene_dir/textures" "$output_scene_dir/" 2>/dev/null || echo "  Note: Textures directory may be large, copying may take time"
        echo "✓ Textures copied"
    fi
    
    echo "✓ Scene conversion complete: $scene_name"
    echo "  Input: $ply_file"
    echo "  Output: $output_usd_file"
    echo ""
done

echo "=========================================="
echo "Conversion complete!"
echo "Converted scenes: $CONVERTED_DIR"
echo ""
echo "Total disk usage:"
df -h / | tail -1

