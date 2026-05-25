"""Assemble final objaverse++ pack from user-ticked picklist.

Reads selected.json (output of parse_picks.py --json), copies USDs + textures
into final_pack/, generates clean manifest.json.

Layout:
  final_pack/
    <UID>.usd            # wrapper for new, or sample<N>.usd for existing
    _raw/<UID>.usd       # raw geom + material
    _raw/textures/*.png  # texture files referenced by _raw
    manifest.json
"""
import json, os, shutil, sys, glob
from pxr import Usd, UsdGeom

WORK = "/home/user/isaacsim/SpatialGym/objaverse++/_work"
EXIST = "/home/user/isaacsim/SpatialGym/SpatialGym_IsaacLab/assets/data/figural/objaverse++"
STAGING = os.path.join(WORK, "staging")
OUT = os.path.join(WORK, "final_pack")
OUT_RAW = os.path.join(OUT, "_raw")
OUT_TEX = os.path.join(OUT_RAW, "textures")

# Reset output
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT_TEX, exist_ok=True)

sel = json.load(open(os.path.join(WORK, "selected.json")))
existing_manifest = json.load(open(os.path.join(EXIST, "manifest.json")))
existing_by_id = {o["id"]: o for o in existing_manifest["objects"]}
staging_manifest = json.load(open(os.path.join(STAGING, "manifest.json")))
staging_by_uid = {o["UID"]: o for o in staging_manifest["objects"]}

objects = []
copied = {"usd": 0, "raw_usd": 0, "tex": 0}

for slug in sel["ticked"]:
    if slug.startswith("existing_"):
        sid = slug[len("existing_"):]                      # e.g. sample1271
        if sid not in existing_by_id:
            print("SKIP %s: not in existing manifest" % slug); continue
        meta = existing_by_id[sid]
        src_usd = os.path.join(EXIST, sid + ".usd")
        src_raw = os.path.join(EXIST, "_raw", sid + ".usd")
        dst_usd = os.path.join(OUT, sid + ".usd")
        dst_raw = os.path.join(OUT_RAW, sid + ".usd")
        tex_prefix = sid                                  # sample1271_*
        out_entry = {
            "id": sid,
            "usd": sid + ".usd",
            "objaverse_id": meta.get("objaverse_id"),
            "category": meta.get("category"),
            "difficulty": meta.get("difficulty", 1),
            "source": "existing",
        }
    elif slug.startswith("new_"):
        uid = slug[len("new_"):]
        if uid not in staging_by_uid:
            print("SKIP %s: not in staging manifest" % slug); continue
        meta = staging_by_uid[uid]
        src_usd = os.path.join(STAGING, uid + ".usd")
        src_raw = os.path.join(STAGING, "_raw", uid + ".usd")
        dst_usd = os.path.join(OUT, uid + ".usd")
        dst_raw = os.path.join(OUT_RAW, uid + ".usd")
        tex_prefix = uid
        out_entry = {
            "id": uid,
            "usd": uid + ".usd",
            "objaverse_id": uid,
            "score": meta.get("score"),
            "style": meta.get("style"),
            "density": meta.get("density"),
            "difficulty": 1,
            "source": "new",
        }
    else:
        print("SKIP unknown slug:", slug); continue

    # Copy USDs
    if not os.path.isfile(src_usd):
        print("MISSING wrapper:", src_usd); continue
    if not os.path.isfile(src_raw):
        print("MISSING raw:", src_raw); continue
    shutil.copy2(src_usd, dst_usd); copied["usd"] += 1
    shutil.copy2(src_raw, dst_raw); copied["raw_usd"] += 1

    # Copy matching textures
    src_tex_dir = os.path.join(os.path.dirname(src_raw), "textures")
    if os.path.isdir(src_tex_dir):
        for f in os.listdir(src_tex_dir):
            if f.startswith(tex_prefix + "_"):
                shutil.copy2(os.path.join(src_tex_dir, f), os.path.join(OUT_TEX, f))
                copied["tex"] += 1

    objects.append(out_entry)

# Write manifest
with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump({"objects": objects, "source": "objaverse++ picklist 2026-05-18"}, f, indent=2)

print()
print("=== assembled %d / %d ===" % (len(objects), len(sel["ticked"])))
print("  USDs: %d wrapper + %d raw" % (copied["usd"], copied["raw_usd"]))
print("  textures copied: %d" % copied["tex"])
print()

# Final bbox verification
print("=== bbox verification ===")
bad = 0
for o in objects:
    p = os.path.join(OUT, o["usd"])
    s = Usd.Stage.Open(p)
    dp = s.GetDefaultPrim()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default","render"])
    b = bc.ComputeWorldBound(dp).GetBox()
    mn, mx = b.GetMin(), b.GetMax()
    hx, hy, hz = (mx[0]-mn[0])/2, (mx[1]-mn[1])/2, (mx[2]-mn[2])/2
    cx, cy, cz = (mn[0]+mx[0])/2, (mn[1]+mx[1])/2, (mn[2]+mx[2])/2
    mh = max(hx, hy, hz); dr = max(abs(cx), abs(cy), abs(cz))
    if mh > 0.81 or dr > 0.02:
        bad += 1
        print("  BAD %s: max_half=%.3f drift=%.4f" % (o["id"], mh, dr))
print("  bad: %d / %d" % (bad, len(objects)))

# Size summary
total = 0
for root, _, files in os.walk(OUT):
    for f in files:
        total += os.path.getsize(os.path.join(root, f))
print()
print("final_pack size: %.1f MB" % (total/1024/1024))
print("location: %s" % OUT)
