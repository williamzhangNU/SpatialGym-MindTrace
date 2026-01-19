import bpy
import sys
import os


def convert_ply_to_usd(input_ply: str, output_usd: str):
    """
    Convert a single PLY file to USD format using Blender.
    Note: Blender may need addon for PLY import, but we'll try direct import first.

    Args:
        input_ply (str): Path to the input PLY file.
        output_usd (str): Path to save the converted USD file.
    """
    # Reset Blender scene to a clean state
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Import PLY file
    # Note: Blender's built-in PLY import might work, but we can also use pymeshlab if needed
    try:
        bpy.ops.wm.ply_import(filepath=input_ply)
    except:
        # If direct import fails, we might need to use a different method
        # For now, print error
        print(f"Error: Could not import PLY file directly. Blender may need additional setup.")
        print(f"Alternative: Convert PLY -> OBJ first using ply2obj.py, then OBJ -> USD")
        return False

    # Export to USD
    bpy.ops.wm.usd_export(filepath=output_usd, export_materials=True)
    return True


def process_file(input_ply: str, output_dir: str):
    """
    Process a single PLY file and export it as USD in the given output directory.

    Args:
        input_ply (str): Path to the input PLY file.
        output_dir (str): Directory where the USD file will be saved.
    """
    filename = os.path.splitext(os.path.basename(input_ply))[0] + ".usd"
    output_usd = os.path.join(output_dir, filename)

    print(f"Transforming: {input_ply} -> {output_usd}")
    if convert_ply_to_usd(input_ply, output_usd):
        print(f"Conversion complete: {output_usd}")
    else:
        print(f"Conversion failed: {input_ply}")


if __name__ == "__main__":
    if "--" in sys.argv:
        try:
            input_path = sys.argv[sys.argv.index("--") + 1]
        except IndexError:
            print("Error: Missing input file after '--'")
            sys.exit(1)
        output_dir = sys.argv[sys.argv.index("--") + 2] if len(sys.argv) > sys.argv.index("--") + 2 else None
    else:
        if len(sys.argv) < 2:
            print("Usage: blender -b -P ply2usd.py -- <input PLY file> [output folder]")
            sys.exit(1)
        input_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    if not os.path.exists(input_path):
        print(f"Error: Input path does not exist: {input_path}")
        sys.exit(1)

    if os.path.isfile(input_path) and input_path.lower().endswith(".ply"):
        output_dir = output_dir or os.path.dirname(input_path)
        os.makedirs(output_dir, exist_ok=True)
        process_file(input_path, output_dir)
    else:
        print(f"Error: Invalid input path, not a PLY file: {input_path}")
        sys.exit(1)
