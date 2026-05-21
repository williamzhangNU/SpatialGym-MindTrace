"""Other-3-tables look render — level camera, grid vs flat floor.

Real evaluate.py renders at 1024 px. Fixed: object (0,0,1.65); camera
(-4.7,0,1.65) — level with the object, facing it head-on; preview's original
lighting (dome 600, key 200000 radius 0.70). Varied: the 3 non-table0008 base
USDs (all radius 1.25 m) x the booth floor (``floor_grid.usd`` vs flat grey).

PR-SAFE: temporarily rewrites mental_rotation_studio.py + adds extend_path to the
3 spatial_gym __init__.py, restores every file in ``finally``. The staged PR is
never touched.

    python3 size_exp_eval.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

REPO = Path("/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab")
MRS = REPO / "source/spatial_gym_core/spatial_gym/core/scenes/mental_rotation_studio.py"
INITS = [REPO / f"source/spatial_gym_{d}/spatial_gym/__init__.py"
         for d in ("core", "environmental", "figural")]
OUT = REPO / "tests_jingwen/attitude_matching/size_exp"
LOG_ROOT = REPO / "logs/SpatialGym-MentalRotation-v0/random"
PYTHON = "/home/user/isaacsim/python.sh"
ISAACLABROOT = "/root/IsaacLab"

_GRID_FLOOR = "spawn=sim_utils.UsdFileCfg(usd_path=_FLOOR_USD),"
_FLAT_FLOOR = ("spawn=sim_utils.CuboidCfg(size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02), "
               "visual_material=sim_utils.PreviewSurfaceCfg("
               "diffuse_color=(0.13, 0.13, 0.14), roughness=0.9)),")

# (table label, radius-1.25 m USD)
TABLES = [
    ("table0007", OUT / "table0007_r1.25.usd"),
    ("table0009", OUT / "table0009_r1.25.usd"),
    ("table0035t0002", OUT / "table0035t0002_r1.25.usd"),
]
# (floor label, use the flat preview-style floor?)
FLOORS = [("grid", False), ("flat", True)]

_PR_DISPLAY_BASE_LINE = (
    '_DISPLAY_BASE_USD = str(_ASSETS / "table_bases" / "base_kujiale0003_table0008.usd")')
_EXTEND_PATH = ("# spatial_gym namespace package\nfrom pkgutil import extend_path\n"
                "\n__path__ = extend_path(__path__, __name__)\n")


def _env() -> dict:
    e = dict(os.environ)
    e["PYTHONPATH"] = ":".join([
        f"{ISAACLABROOT}/source/isaaclab", f"{ISAACLABROOT}/source/isaaclab_tasks",
        f"{ISAACLABROOT}/source/isaaclab_assets", f"{ISAACLABROOT}/source/isaaclab_rl",
        f"{REPO}/source/spatial_gym_core", f"{REPO}/source/spatial_gym_environmental",
        f"{REPO}/source/spatial_gym_figural", e.get("PYTHONPATH", ""),
    ])
    e["ISAACLABROOT"] = ISAACLABROOT
    return e


def main() -> None:
    OUT.mkdir(exist_ok=True)
    orig_mrs = MRS.read_text()
    orig_inits = [p.read_text() for p in INITS]
    env = _env()
    done: list[tuple[str, str]] = []

    try:
        for p in INITS:                       # namespace fix (temporary)
            p.write_text(_EXTEND_PATH)

        for table_label, table_usd in TABLES:
            for floor_label, flat in FLOORS:
                m = orig_mrs
                m = m.replace(_PR_DISPLAY_BASE_LINE, f'_DISPLAY_BASE_USD = "{table_usd}"')
                m = m.replace(
                    "OBJECT_CENTER: tuple[float, float, float] = (0.0, 0.0, 1.2)",
                    "OBJECT_CENTER: tuple[float, float, float] = (0.0, 0.0, 1.65)")
                m = m.replace(
                    "CAMERA_EYE: tuple[float, float, float] = (-4.0, 0.0, 1.2)",
                    "CAMERA_EYE: tuple[float, float, float] = (-4.7, 0.0, 1.65)")
                if flat:
                    m = m.replace(_GRID_FLOOR, _FLAT_FLOOR)
                MRS.write_text(m)

                tag = f"{table_label}_{floor_label}"
                print(f"[size_exp_eval] {tag}", flush=True)
                r = subprocess.run(
                    [PYTHON, "scripts/evaluate.py", "--task", "SpatialGym-MentalRotation-v0",
                     "--agent", "random", "--headless", "--max_turns", "1",
                     "--save_trajectories", "--log_image_envs", "1",
                     "env.camera_width=1024", "env.camera_height=1024",
                     "env.num_render_warmup=12"],
                    cwd=REPO, env=env, capture_output=True, text=True, timeout=360,
                )
                runs = sorted(LOG_ROOT.glob("run_*"), key=os.path.getmtime)
                img = (runs[-1] / "images" / "env0_t0_1.png") if runs else None
                if img and img.is_file():
                    shutil.copy(img, OUT / f"level_{tag}.png")
                    done.append((tag, "ok"))
                    print(f"[size_exp_eval]   -> level_{tag}.png", flush=True)
                else:
                    done.append((tag, "FAIL"))
                    print(f"[size_exp_eval]   FAIL ({tag}); tail:\n{r.stdout[-700:]}", flush=True)
    finally:
        MRS.write_text(orig_mrs)
        for p, o in zip(INITS, orig_inits):
            p.write_text(o)
        print("[size_exp_eval] restored mental_rotation_studio.py + 3 __init__.py", flush=True)

    ok = sum(s == "ok" for _, s in done)
    print(f"[size_exp_eval] done — {ok}/{len(done)} ok -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
