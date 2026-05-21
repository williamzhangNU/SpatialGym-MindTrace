"""Verify the baked mr-table-base PR — full evaluate.py flow, default config.

Runs the Mental Rotation task through scripts/evaluate.py with the random agent
at the env's real defaults (512x512, num_render_warmup 8) — no CLI overrides —
so the rendered image is exactly what the shipped PR produces.

The scene files are already baked (table0008 r1.25, flat grey floor, level
camera); this driver only adds extend_path to the 3 spatial_gym __init__.py so
the namespace packages merge under PYTHONPATH, then restores them in ``finally``.
The staged PR is never touched.

    python3 verify_eval.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

REPO = Path("/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab")
INITS = [REPO / f"source/spatial_gym_{d}/spatial_gym/__init__.py"
         for d in ("core", "environmental", "figural")]
OUT = REPO / "tests_jingwen/attitude_matching/size_exp"
LOG_ROOT = REPO / "logs/SpatialGym-MentalRotation-v0/random"
PYTHON = "/home/user/isaacsim/python.sh"
ISAACLABROOT = "/root/IsaacLab"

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
    orig_inits = [p.read_text() for p in INITS]
    try:
        for p in INITS:
            p.write_text(_EXTEND_PATH)
        print("[verify_eval] running evaluate.py — env defaults, no CLI overrides", flush=True)
        r = subprocess.run(
            [PYTHON, "scripts/evaluate.py", "--task", "SpatialGym-MentalRotation-v0",
             "--agent", "random", "--headless", "--max_turns", "1",
             "--save_trajectories", "--log_image_envs", "1"],
            cwd=REPO, env=_env(), capture_output=True, text=True, timeout=360,
        )
    finally:
        for p, o in zip(INITS, orig_inits):
            p.write_text(o)
        print("[verify_eval] restored 3 __init__.py", flush=True)

    runs = sorted(LOG_ROOT.glob("run_*"), key=os.path.getmtime)
    img = (runs[-1] / "images" / "env0_t0_1.png") if runs else None
    if img and img.is_file():
        shutil.copy(img, OUT / "verify_final.png")
        print(f"[verify_eval] OK -> {OUT / 'verify_final.png'}  (src {img})", flush=True)
    else:
        print(f"[verify_eval] FAIL — no image; stdout tail:\n{r.stdout[-1500:]}", flush=True)
        print(f"stderr tail:\n{r.stderr[-800:]}", flush=True)


if __name__ == "__main__":
    main()
