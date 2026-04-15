"""Generate website2 interactive demo from existing camera_reloc_test renders.

Scans all camera_reloc_test directories in test_subset, reads the difficulty
level from each dir's index.html, copies s00_*.png images to website2, and
generates a combined interactive index.html.

Usage:
    python generate_website2.py \
        --data-dir /home/user/jingwen/Data/test_subset \
        --out-dir  /home/user/jingwen/Data/website2
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


def find_reloc_test_dirs(data_dir: Path) -> list[Path]:
    """Find all camera_reloc_d{N} dirs (preferred) or camera_reloc_test (legacy)."""
    results = []
    # New style: camera_reloc_d1 / camera_reloc_d2 / camera_reloc_d3
    for p in sorted(data_dir.rglob("camera_reloc_d[123]")):
        if p.is_dir():
            results.append(p)
    # Legacy fallback: camera_reloc_test (skip mujoco subdirs)
    if not results:
        for p in sorted(data_dir.rglob("camera_reloc_test")):
            if "mujoco" in str(p):
                continue
            if p.is_dir():
                results.append(p)
    return results


def read_difficulty(test_dir: Path) -> int | None:
    """Read difficulty from dir name (camera_reloc_d{N}) or fallback to index.html."""
    m = re.search(r"camera_reloc_d(\d)", test_dir.name)
    if m:
        return int(m.group(1))
    # Legacy: read from index.html
    idx = test_dir / "index.html"
    if not idx.exists():
        return None
    m = re.search(r"Difficulty:\s*(\d+)", idx.read_text())
    return int(m.group(1)) if m else None


def scene_short_name(test_dir: Path) -> str:
    """Derive a short scene name from the path."""
    # test_dir is e.g. .../interioragent/kujiale_0003/camera_reloc_test
    # scene dir = test_dir.parent, scene name = test_dir.parent.name
    return test_dir.parent.name


def copy_scenario(test_dir: Path, scenario: int, dest_dir: Path) -> list[str]:
    """Copy s{NN}_*.png images to dest_dir. Returns sorted step filenames."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"s{scenario:02d}_"
    pngs = sorted(test_dir.glob(f"{prefix}*.png"))
    for p in pngs:
        shutil.copy2(p, dest_dir / p.name)
    # Return step images (exclude goal/init/fov/curve)
    steps = sorted(
        p.name for p in pngs
        if re.match(rf"s{scenario:02d}_step\d+_", p.name)
    )
    return steps


def generate_index(scenes: list[dict], out_dir: Path) -> None:
    """Generate the combined website2/index.html."""
    scenes_js = "[\n"
    for sc in scenes:
        steps_js = ", ".join(f'"{s}"' for s in sc["steps"])
        scenes_js += f'  {{"id": "{sc["id"]}", "name": "{sc["name"]}", "steps": [{steps_js}]}},\n'
    scenes_js += "]"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SpatialGym — Camera Relocalization</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background: #ffffff; color: #222; font-family: 'Segoe UI', system-ui, sans-serif; padding-bottom: 40px; }}
.header {{ background: #f5f5f5; padding: 20px 30px; border-bottom: 2px solid #ddd; margin-bottom: 24px; }}
.header h1 {{ font-size: 22px; color: #c0392b; margin-bottom: 4px; }}
.header p {{ font-size: 13px; color: #777; }}
.sc {{ background: #fafafa; border-radius: 8px; padding: 16px 20px; margin: 0 30px 24px; border: 1px solid #ddd; }}
.sc h2 {{ color: #c0392b; font-size: 17px; margin-bottom: 4px; }}
.sc .tag {{ color: #2980b9; font-size: 12px; margin-bottom: 12px; }}
.player-row {{ display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; }}
.goal-box, .player-box {{ text-align: center; flex-shrink: 0; }}
.goal-box img, .player-box img {{ height: 260px; width: auto; border-radius: 4px; }}
.goal-box img {{ border: 3px solid #27ae60; }}
.player-box img {{ border: 3px solid #2980b9; }}
.goal-box .lb {{ font-size: 12px; color: #27ae60; margin-bottom: 4px; font-weight: bold; }}
.player-box .lb {{ font-size: 12px; color: #555; margin-bottom: 4px; min-height: 18px; }}
.controls {{ display: flex; gap: 8px; margin-top: 8px; align-items: center; justify-content: center; }}
.controls button {{ background: #ecf0f1; border: 1px solid #bdc3c7; color: #333;
  padding: 4px 12px; border-radius: 4px; cursor: pointer; font-size: 13px; }}
.controls button:hover {{ background: #d5dbdb; }}
.controls button.on {{ background: #c0392b; border-color: #c0392b; color: #fff; }}
.controls .info {{ color: #888; font-size: 12px; min-width: 90px; text-align: center; }}
.pbar {{ width: 100%; height: 4px; background: #ddd; border-radius: 2px; margin-top: 6px; overflow: hidden; }}
.pbar .fill {{ height: 100%; background: #c0392b; transition: width 0.15s; }}
.charts {{ display: flex; gap: 12px; margin-top: 12px; align-items: flex-start; flex-wrap: wrap; }}
.charts img {{ max-height: 220px; border-radius: 4px; border: 1px solid #ccc; }}
</style>
</head>
<body>
<div class="header">
  <h1>SpatialGym — Camera Relocalization</h1>
  <p>3D ray casting FOV | Height-aware obstacle occlusion | Best-yaw goal &amp; init | Pre-computed difficulty scores</p>
</div>
<div id="root"></div>
<script>
const SCENES = {scenes_js};

const players = {{}};
const root = document.getElementById("root");

function parseLabel(fname) {{
  const m = fname.match(/step(\\d+)_(.+)\\.png$/);
  return m ? parseInt(m[1]) + ": " + m[2] : fname;
}}

SCENES.forEach((sc, idx) => {{
  const dir = sc.id;
  const pid = "p" + idx;
  const frames = [{{ src: dir + "/s00_init.png", label: "INIT" }}];
  sc.steps.forEach(f => frames.push({{ src: dir + "/" + f, label: parseLabel(f) }}));
  players[pid] = {{ frames: frames, cur: 0, timer: null }};

  const div = document.createElement("div");
  div.className = "sc";
  div.innerHTML =
    '<h2>' + sc.name + '</h2>' +
    '<div class="tag">' + sc.steps.length + ' steps</div>' +
    '<div class="player-row">' +
      '<div class="goal-box">' +
        '<div class="lb">GOAL</div>' +
        '<img src="' + dir + '/s00_goal.png">' +
      '</div>' +
      '<div class="player-box">' +
        '<div class="lb" id="lb-' + pid + '">INIT</div>' +
        '<img id="img-' + pid + '" src="' + frames[0].src + '">' +
        '<div class="pbar"><div class="fill" id="bar-' + pid + '" style="width:0%"></div></div>' +
        '<div class="controls">' +
          '<button onclick="prev(\\'' + pid + '\\')">&laquo;</button>' +
          '<button id="btn-' + pid + '" onclick="toggle(\\'' + pid + '\\')">&#9654; Play</button>' +
          '<button onclick="next(\\'' + pid + '\\')">&raquo;</button>' +
          '<span class="info" id="inf-' + pid + '">0 / ' + (frames.length - 1) + '</span>' +
        '</div>' +
      '</div>' +
    '</div>' +
    '<div class="charts">' +
      '<img src="' + dir + '/s00_fov.png" onerror="this.style.display=\\'none\\'">' +
      '<img src="' + dir + '/s00_curve.png" onerror="this.style.display=\\'none\\'">' +
    '</div>';
  root.appendChild(div);
  frames.forEach(f => {{ const img = new Image(); img.src = f.src; }});
}});

function upd(id) {{
  const p = players[id], f = p.frames[p.cur];
  document.getElementById("img-" + id).src = f.src;
  document.getElementById("lb-" + id).textContent = f.label;
  document.getElementById("inf-" + id).textContent = p.cur + " / " + (p.frames.length - 1);
  document.getElementById("bar-" + id).style.width = (p.frames.length > 1 ? p.cur / (p.frames.length - 1) * 100 : 0) + "%";
}}
function next(id) {{ const p = players[id]; if (p.cur < p.frames.length - 1) {{ p.cur++; upd(id); }} else stop(id); }}
function prev(id) {{ const p = players[id]; if (p.cur > 0) {{ p.cur--; upd(id); }} }}
function toggle(id) {{
  const p = players[id];
  if (p.timer) {{ stop(id); }} else {{
    if (p.cur >= p.frames.length - 1) p.cur = 0;
    p.timer = setInterval(function() {{ next(id); }}, 600);
    document.getElementById("btn-" + id).innerHTML = "&#9724; Stop";
    document.getElementById("btn-" + id).classList.add("on");
  }}
}}
function stop(id) {{
  const p = players[id];
  if (p.timer) {{ clearInterval(p.timer); p.timer = null; }}
  document.getElementById("btn-" + id).innerHTML = "&#9654; Play";
  document.getElementById("btn-" + id).classList.remove("on");
}}
</script>
</body>
</html>"""
    (out_dir / "index.html").write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/home/user/jingwen/Data/test_subset"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("/home/user/jingwen/Data/website2"))
    parser.add_argument("--scenario", type=int, default=0,
                        help="Which scenario index (s00, s01, ...) to use per scene")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    test_dirs = find_reloc_test_dirs(args.data_dir)
    print(f"Found {len(test_dirs)} camera_reloc_test dirs")

    scenes: list[dict] = []
    for test_dir in test_dirs:
        difficulty = read_difficulty(test_dir)
        if difficulty is None:
            print(f"  SKIP {test_dir} — could not read difficulty")
            continue

        name = scene_short_name(test_dir)
        scene_id = f"{name}_d{difficulty}"
        dest = args.out_dir / scene_id

        steps = copy_scenario(test_dir, args.scenario, dest)
        if not steps:
            print(f"  SKIP {scene_id} — no step images for s{args.scenario:02d}")
            continue

        scenes.append({"id": scene_id, "name": scene_id, "steps": steps})
        print(f"  {scene_id}: {len(steps)} steps")

    scenes.sort(key=lambda s: s["id"])
    generate_index(scenes, args.out_dir)
    print(f"\nGenerated {len(scenes)} scenes → {args.out_dir}/index.html")
    print(f"  View at: http://localhost:8889/jingwen/Data/website/index.html")


if __name__ == "__main__":
    main()
