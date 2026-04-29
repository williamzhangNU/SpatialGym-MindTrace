"""Aggregate per-dataset validation outputs into a single HTML report.

Reads from ``logs/validate_pipeline/<dataset>/<scene_slug>/`` (produced by
``validate_preprocess.py`` + ``validate_render.py``) and writes
``index.html`` at the root. One card per scene; scenes grouped by dataset.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

DATASETS = ["interioragent", "internscenes-gen", "scenesmith"]

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/validate_pipeline"))
args = parser.parse_args()


def _format_difficulty_counts(manifest_entry: dict) -> str:
    """Read d1/d2/d3 counts from new ``difficulty_counts`` nested dict."""
    counts = manifest_entry.get("difficulty_counts") or {}
    return f"{counts.get('d1', '?')} / {counts.get('d2', '?')} / {counts.get('d3', '?')}"


def render_scene_card(ds: str, scene_dir: Path) -> str:
    info_path = scene_dir / "pair_info.json"
    if not info_path.exists():
        return (f"<article class='scene'><h3>{html.escape(scene_dir.name)}</h3>"
                f"<p><em>missing pair_info.json</em></p></article>")
    info = json.loads(info_path.read_text())
    manifest_entry = info.get("scene_entry", {})
    rendered = info.get("rendered_pair") or {}

    rows = [
        ("scene_id", info.get("scene_id")),
        ("n_pairs_total", f"{info.get('n_pairs_total'):,}"
            if isinstance(info.get("n_pairs_total"), int) else info.get("n_pairs_total")),
        ("d1 / d2 / d3", _format_difficulty_counts(manifest_entry)),
        ("preprocess", info.get("preprocess_status")),
        ("preprocess (s)", info.get("preprocess_elapsed_sec")),
    ]
    if rendered:
        rows += [
            ("init (ix,iy,yaw)", tuple(rendered.get("init_ix_iy_yaw", []))),
            ("goal (ix,iy,yaw)", tuple(rendered.get("goal_ix_iy_yaw", []))),
            ("BFS dist", rendered.get("bfs_distance")),
        ]
    rel = f"{ds}/{scene_dir.name}"
    table_rows = "\n".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in rows
    )
    return f"""
<article class='scene'>
  <h3>{html.escape(info.get('scene_id', scene_dir.name))}</h3>
  <div class='imgs'>
    <figure><img src="{rel}/walkable_grid.png"><figcaption>walkable grid</figcaption></figure>
    <figure><img src="{rel}/init.png"><figcaption>init</figcaption></figure>
    <figure><img src="{rel}/goal.png"><figcaption>goal</figcaption></figure>
  </div>
  <table class='info'>{table_rows}</table>
</article>
"""


sections: list[str] = []
for ds in DATASETS:
    ds_dir = args.root / ds
    if not ds_dir.exists():
        sections.append(f"<section><h2>{ds}</h2><p><em>missing: {ds_dir}</em></p></section>")
        continue
    scene_dirs = sorted(p for p in ds_dir.iterdir() if p.is_dir())
    if not scene_dirs:
        sections.append(f"<section><h2>{ds}</h2><p><em>no scenes</em></p></section>")
        continue
    cards = "\n".join(render_scene_card(ds, sd) for sd in scene_dirs)
    sections.append(
        f"<section><h2>{html.escape(ds)} "
        f"<span class='count'>({len(scene_dirs)} scenes)</span></h2>"
        f"<div class='grid'>{cards}</div></section>"
    )

page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>CameraRelocalization validation</title>
<style>
  body {{ font: 13px/1.5 system-ui, sans-serif; margin: 24px; color: #222; background: #fafafa; }}
  h1 {{ margin-top: 0; }}
  section {{ background: #fff; padding: 16px 20px; margin: 16px 0; border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  h2 .count {{ color: #888; font-weight: 400; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 16px; }}
  article.scene {{ border: 1px solid #e4e4e4; border-radius: 6px; padding: 10px 12px; background: #fdfdfd; }}
  article.scene h3 {{ margin: 0 0 8px 0; font-size: 14px; color: #333; font-family: ui-monospace, monospace; }}
  .imgs {{ display: flex; gap: 6px; flex-wrap: nowrap; }}
  .imgs figure {{ margin: 0; flex: 1; min-width: 0; }}
  .imgs img {{ width: 100%; height: auto; display: block; border: 1px solid #ddd; }}
  .imgs figcaption {{ font-size: 11px; color: #666; margin-top: 2px; text-align: center; }}
  table.info {{ border-collapse: collapse; margin-top: 8px; font-size: 12px; }}
  table.info th, table.info td {{ text-align: left; padding: 2px 10px 2px 0; }}
  table.info th {{ color: #666; font-weight: 500; white-space: nowrap; }}
</style></head><body>
<h1>CameraRelocalization end-to-end validation</h1>
<p>Re-ran preprocess (walkable grid + difficulty scores + PNG) and rendered init/goal
at difficulty=1 using the current SceneCfg lighting. Multiple scenes per dataset to
reduce per-scene bias.</p>
{"".join(sections)}
</body></html>
"""

out_path = args.root / "index.html"
out_path.write_text(page)
print(f"[build_html] wrote {out_path}")
