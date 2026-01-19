"""
Convert PLY to OBJ with material using Blender.
This version creates UV mapping and bakes vertex colors to texture,
generating OBJ + MTL + PNG files.
Based on InfiniteWorld's ply2obj_bpy.py
"""

import bpy
import argparse
import sys
import os


def get_args():
    # When run from Blender, arguments come after '--'
    # Adjust sys.argv if needed
    if len(sys.argv) > 1 and sys.argv[1] == '--':
        sys.argv = [sys.argv[0]] + sys.argv[2:]
    
    parser = argparse.ArgumentParser(description="Convert PLY to OBJ using Blender with material")
    parser.add_argument("--input", type=str, help="Input PLY file", required=True)
    parser.add_argument("--output", type=str, help="Output OBJ file", required=True)
    parser.add_argument("--width", type=int, help="Texture width (and height)", default=4096)
    return parser.parse_args()


def main(args):
    input_ply = args.input
    output_obj = args.output
    
    # Generate output file paths
    name, _ = os.path.splitext(output_obj)
    output_png = f"{name}.png"
    output_mtl = f"{name}.mtl"
    
    print(f"Input PLY: {input_ply}")
    print(f"Output OBJ: {output_obj}")
    print(f"Output PNG: {output_png}")
    print(f"Output MTL: {output_mtl}")
    
    # Clear scene
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="MESH")
    bpy.ops.object.delete(use_global=False)
    
    # Import PLY
    print("Importing PLY...")
    try:
        bpy.ops.import_mesh.ply(filepath=input_ply)
    except AttributeError:
        # Try alternative import method for newer Blender versions
        try:
            bpy.ops.wm.ply_import(filepath=input_ply)
        except AttributeError:
            # Last resort: try io_mesh_ply addon
            import addon_utils
            addon_utils.enable("io_mesh_ply", default_set=True, persistent=True)
            bpy.ops.import_mesh.ply(filepath=input_ply)
    
    # Get the imported object
    obj = bpy.context.active_object
    if obj is None:
        print("ERROR: No mesh imported")
        return False
    
    # Create UV mapping
    print("Creating UV mapping...")
    bpy.ops.object.editmode_toggle()
    bpy.ops.uv.smart_project()
    bpy.ops.object.editmode_toggle()
    
    # Create material with vertex colors
    print("Creating material...")
    material = bpy.data.materials.new(name="VertexColorMaterial")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    
    # Add vertex color input
    input_node = nodes.new("ShaderNodeVertexColor")
    bsdf_node = nodes.get("Principled BSDF")
    
    # Link vertex color to BSDF
    material.node_tree.links.new(bsdf_node.inputs["Base Color"], input_node.outputs["Color"])
    
    # Create texture for baking
    texture_node = nodes.new("ShaderNodeTexImage")
    image = bpy.data.images.new(name="BakedTexture", width=args.width, height=args.width)
    texture_node.image = image
    
    # Set render engine to CYCLES
    bpy.context.scene.render.engine = "CYCLES"
    
    # Assign material
    obj.active_material = material
    
    # Bake vertex colors to texture
    print("Baking vertex colors to texture...")
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, use_clear=True)
    
    # Save baked texture
    print(f"Saving baked texture to {output_png}...")
    image.save_render(output_png)
    
    # Update texture node to use saved image
    image.filepath = os.path.basename(output_png)
    
    # Switch to texture-based material
    material.node_tree.links.new(bsdf_node.inputs["Base Color"], texture_node.outputs["Color"])
    
    # Export OBJ with materials
    print(f"Exporting OBJ to {output_obj}...")
    try:
        bpy.ops.export_scene.obj(
            filepath=output_obj,
            use_materials=True,
            use_uv_coords=True,
            use_normals=True
        )
    except AttributeError:
        # Try alternative export method for Blender 5.0+
        try:
            bpy.ops.wm.obj_export(
                filepath=output_obj,
                export_materials=True,
                export_uv=True,
                export_normals=True
            )
        except AttributeError:
            # Fallback to legacy method
            bpy.ops.wavefront_export(
                filepath=output_obj,
                check_existing=False,
                use_materials=True,
                use_uv_coords=True,
                use_normals=True
            )
    
    print("✓ Conversion complete!")
    return True


if __name__ == "__main__":
    # When run with Blender: blender -b -P script.py -- --input X --output Y
    # Blender passes arguments after '--' to the script
    if "--" in sys.argv:
        # Extract arguments after '--'
        argv = sys.argv[sys.argv.index("--") + 1:]
        # Override sys.argv for argparse
        sys.argv = [sys.argv[0]] + argv
    
    try:
        args = get_args()
        success = main(args)
        sys.exit(0 if success else 1)
    except SystemExit:
        raise
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

