"""Render all 4 table bases through evaluate.py — post-prune verification.

For each of the 4 base USDs, points the Mental Rotation scene's
``_DISPLAY_BASE_USD`` at it and runs scripts/evaluate.py with the random agent
at the env's real defaults (768x768). Confirms every table still loads and
renders correctly after the unused ``.mdl`` files were pruned from ``_src/``.

PR-SAFE: temporarily rewrites mental_rotation_studio.py + adds extend_path to the
3 spatial_gym __init__.py, restores every file in ``finally``.

    python3 render_4tables.py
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

# (label, base USD filename) — table0008 is the committed default.
TABLES = [
    ("table0007", "base_kujiale0003_table0007.usd"),
    ("table0008", "base_kujiale0003_table0008.usd"),
    ("table0009", "base_kujiale0003_table0009.usd"),
    ("table0035", "base_kujiale0035_table0002.usd"),
]
_ACTIVE = "base_kujiale0003_table0008.usd"  # the line baked in mental_rotation_studio.py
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
    orig_mrs = MRS.read_text()
    orig_inits = [p.read_text() for p in INITS]
    env = _env()
    done: list[tuple[str, str]] = []

    try:
        for p in INITS:
            p.write_text(_EXTEND_PATH)

        for label, usd in TABLES:
            MRS.write_text(orig_mrs.replace(_ACTIVE, usd))
            print(f"[render_4tables] {label}: {usd}", flush=True)
            r = subprocess.run(
                [PYTHON, "scripts/evaluate.py", "--task", "SpatialGym-MentalRotation-v0",
                 "--agent", "random", "--headless", "--max_turns", "1",
                 "--save_trajectories", "--log_image_envs", "1"],
                cwd=REPO, env=env, capture_output=True, text=True, timeout=420,
            )
            runs = sorted(LOG_ROOT.glob("run_*"), key=os.path.getmtime)
            img = (runs[-1] / "images" / "env0_t0_1.png") if runs else None
            if img and img.is_file():
                shutil.copy(img, OUT / f"prune_{label}.png")
                done.append((label, "ok"))
                print(f"[render_4tables]   -> prune_{label}.png", flush=True)
            else:
                done.append((label, "FAIL"))
                print(f"[render_4tables]   FAIL ({label}); tail:\n{r.stdout[-800:]}", flush=True)
    finally:
        MRS.write_text(orig_mrs)
        for p, o in zip(INITS, orig_inits):
            p.write_text(o)
        print("[render_4tables] restored mental_rotation_studio.py + 3 __init__.py", flush=True)

    ok = sum(s == "ok" for _, s in done)
    print(f"[render_4tables] done — {ok}/{len(done)} ok -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
