"""Rename all 37 assets in final_pack to obj_NNNN (zero-padded 4 digits).

Order: existing first (sorted by current sample id), then new (sorted alphabetically by UID).
Update USD wrapper references, textures, and manifest accordingly.
"""
import json, os, shutil, re
from pxr import Sdf, Usd

PACK = "/home/user/isaacsim/SpatialGym/objaverse++/_work/final_pack"
RAW = os.path.join(PACK, "_raw")
TEX = os.path.join(RAW, "textures")

manifest = json.load(open(os.path.join(PACK, "manifest.json")))
objs = manifest["objects"]

# Order: existing first (by original id, natural sort), then new (sorted by UID)
def k_existing(o):
    m = re.match(r"sample(\d+)", o["id"])
    return (0, int(m.group(1)) if m else 1e9)
def k_new(o):
    return (1, o["id"])

ex = sorted([o for o in objs if o["source"] == "existing"], key=k_existing)
nw = sorted([o for o in objs if o["source"] == "new"], key=k_new)
ordered = ex + nw

renamed = []
for i, o in enumerate(ordered, 1):
    new_id = f"obj_{i:04d}"
    old_id = o["id"]
    old_wrap = os.path.join(PACK, old_id + ".usd")
    new_wrap = os.path.join(PACK, new_id + ".usd")
    old_raw = os.path.join(RAW, old_id + ".usd")
    new_raw = os.path.join(RAW, new_id + ".usd")

    # 1. Rename raw USD
    os.rename(old_raw, new_raw)

    # 2. Rename matching textures (old_id_textureN.* → new_id_textureN.*) AND update _raw refs
    tex_renames = {}  # old_filename → new_filename
    for f in os.listdir(TEX):
        if f.startswith(old_id + "_"):
            new_f = new_id + f[len(old_id):]
            os.rename(os.path.join(TEX, f), os.path.join(TEX, new_f))
            tex_renames[f] = new_f

    # 3. Update texture refs INSIDE the raw USD
    if tex_renames:
        s = Usd.Stage.Open(new_raw)
        # Walk prims and patch Sdf.AssetPath attrs
        for prim in s.Traverse():
            for attr in prim.GetAttributes():
                v = attr.Get()
                if isinstance(v, Sdf.AssetPath):
                    p = v.path
                    base = os.path.basename(p)
                    if base in tex_renames:
                        new_p = p.replace(base, tex_renames[base])
                        attr.Set(Sdf.AssetPath(new_p))
        s.Save()

    # 4. Update the wrapper USD: its reference points at _raw/<old_id>.usd → must point at _raw/<new_id>.usd
    s = Usd.Stage.Open(old_wrap)
    layer = s.GetRootLayer()
    # Walk prim specs and update references
    def update_refs(prim_spec):
        if prim_spec.referenceList:
            new_refs = []
            for ref in prim_spec.referenceList.GetAddedOrExplicitItems():
                asset_path = ref.assetPath
                if asset_path:
                    new_asset_path = asset_path.replace(old_id + ".usd", new_id + ".usd")
                    new_ref = Sdf.Reference(assetPath=new_asset_path, primPath=ref.primPath,
                                            layerOffset=ref.layerOffset, customData=ref.customData)
                    new_refs.append(new_ref)
                else:
                    new_refs.append(ref)
            prim_spec.referenceList.ClearEdits()
            for r in new_refs:
                prim_spec.referenceList.Append(r)
        for child in prim_spec.nameChildren:
            update_refs(child)
    for prim_spec in layer.rootPrims:
        update_refs(prim_spec)
    s.Save()
    # Now rename the wrapper file itself
    os.rename(old_wrap, new_wrap)

    # 5. Update manifest entry
    o["id"] = new_id
    o["usd"] = new_id + ".usd"
    # Preserve original_id for traceability
    o["original_id"] = old_id
    renamed.append((old_id, new_id))

# Write updated manifest
with open(os.path.join(PACK, "manifest.json"), "w") as f:
    json.dump({"objects": ordered, "source": manifest.get("source", "objaverse++ picklist")}, f, indent=2)

print("renamed %d assets" % len(renamed))
for old, new in renamed:
    print(" ", new, "<--", old)
