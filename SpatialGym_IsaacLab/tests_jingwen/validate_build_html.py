"""Aggregate per-dataset validation outputs into a single HTML report.

Reads from ``logs/validate_pipeline/<dataset>/`` (produced by
``validate_full_pipeline.py``) and writes ``index.html`` alongside.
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

sections: list[str] = []
for ds in DATASETS:
    ds_dir = args.root / ds
    info_path = ds_dir / "pair_info.json"
    if not info_path.exists():
        sections.append(
            f"<section><h2>{ds}</h2><p><em>missing: {info_path}</em></p></section>"
        )
        continue
    info = json.loads(info_path.read_text())
    manifest_entry = info.get("scene_entry", {})
    rendered = info.get("rendered_pair") or {}

    rows = [
        ("scene_id", info.get("scene_id")),
        ("n_pairs_total", f"{info.get('n_pairs_total'):,}"
            if isinstance(info.get("n_pairs_total"), int) else info.get("n_pairs_total")),
        ("d1 / d2 / d3 (manifest)",
            f"{manifest_entry.get('d1_count')} / "
            f"{manifest_entry.get('d2_count')} / "
            f"{manifest_entry.get('d3_count')}"),
        ("preprocess", info.get("preprocess_status")),
        ("preprocess time (s)", info.get("preprocess_elapsed_sec")),
        ("hash report", " | ".join(info.get("hash_report", []))),
    ]
    if rendered:
        rows += [
            ("rendered init (ix, iy, yaw)", tuple(rendered.get("init_ix_iy_yaw", []))),
            ("rendered goal (ix, iy, yaw)", tuple(rendered.get("goal_ix_iy_yaw", []))),
            ("BFS distance", rendered.get("bfs_distance")),
        ]
    table_rows = "\n".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in rows
    )

    sections.append(f"""
<section>
  <h2>{html.escape(ds)}</h2>
  <table class="info">{table_rows}</table>
  <div class="imgs">
    <figure><img src="{ds}/walkable_grid.png" alt="walkable grid"><figcaption>walkable_grid.png</figcaption></figure>
    <figure><img src="{ds}/init.png" alt="init"><figcaption>init view</figcaption></figure>
    <figure><img src="{ds}/goal.png" alt="goal"><figcaption>goal view</figcaption></figure>
  </div>
</section>
""")

page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>CameraRelocalization validation</title>
<style>
  body {{ font: 14px/1.5 system-ui, sans-serif; margin: 24px; color: #222; background: #fafafa; }}
  h1 {{ margin-top: 0; }}
  section {{ background: #fff; padding: 16px 20px; margin: 16px 0; border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  table.info {{ border-collapse: collapse; margin-bottom: 12px; }}
  table.info th, table.info td {{ text-align: left; padding: 4px 12px 4px 0; }}
  table.info th {{ color: #666; font-weight: 500; white-space: nowrap; }}
  .imgs {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .imgs figure {{ margin: 0; }}
  .imgs img {{ max-width: 380px; max-height: 380px; display: block; border: 1px solid #ddd; }}
  .imgs figcaption {{ font-size: 12px; color: #666; margin-top: 4px; }}
</style></head><body>
<h1>CameraRelocalization end-to-end validation</h1>
<p>Re-ran preprocess (walkable grid + difficulty scores + PNG) and rendered init/goal
at difficulty=1 using the current SceneCfg lighting for one scene per dataset.</p>
{"".join(sections)}
</body></html>
"""

out_path = args.root / "index.html"
out_path.write_text(page)
print(f"[build_html] wrote {out_path}")
