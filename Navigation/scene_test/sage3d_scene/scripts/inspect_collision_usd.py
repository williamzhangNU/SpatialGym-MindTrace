"""
Inspect a SAGE-3D collision USD: list prim types and check for UsdPhysics.CollisionAPI.
Run with Isaac Sim python so pxr is available:
  /path/to/isaacsim/python.sh inspect_collision_usd.py --usd /path/to/839920_collision.usd
Or with any Python that has Usd (e.g. pip install usd-core):
  python inspect_collision_usd.py --usd /path/to/839920_collision.usd
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser(description="Inspect collision USD for Mesh and CollisionAPI")
parser.add_argument("--usd", type=str, required=True, help="Path to collision USD file")
args = parser.parse_args()

if not os.path.isfile(args.usd):
    print("File not found:", args.usd)
    sys.exit(1)

try:
    from pxr import Usd, UsdGeom, UsdPhysics
except ImportError:
    print("Requires pxr (Usd). Run with Isaac Sim: ./python.sh inspect_collision_usd.py --usd ...")
    sys.exit(1)

stage = Usd.Stage.Open(args.usd)
if not stage:
    print("Failed to open USD")
    sys.exit(1)

print("=" * 60)
print("Collision USD inspection:", args.usd)
print("=" * 60)
print("UpAxis:", UsdGeom.GetStageUpAxis(stage))
print("MetersPerUnit:", stage.GetMetadata("metersPerUnit"))
print()

meshes = []
with_collision = 0
for prim in stage.Traverse():
    path = str(prim.GetPath())
    ty = prim.GetTypeName()
    if prim.IsA(UsdGeom.Mesh):
        meshes.append(path)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            with_collision += 1

print("Mesh prims:", len(meshes))
print("Meshes with CollisionAPI:", with_collision)
if meshes and with_collision == 0:
    print()
    print("-> No CollisionAPI on any mesh. Isaac Sim PhysX only uses geometry with")
    print("   UsdPhysics.CollisionAPI, so the occupancy map generator returns empty.")
    print("   generate_occupancy_map.py now applies CollisionAPI in-memory before generating.")
print()
if len(meshes) <= 20:
    for p in meshes:
        print("  ", p)
else:
    for p in meshes[:10]:
        print("  ", p)
    print("  ... and", len(meshes) - 10, "more")
print("=" * 60)
