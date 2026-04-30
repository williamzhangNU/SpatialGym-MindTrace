"""Top-level index for a CameraRelocalization evaluation run across 3 datasets.

Reads each per-dataset run directory's ``summary.json`` for headline stats
and writes ``<root>/index.html`` linking to each dataset's viewer page
(produced by ``generate_eval_website.py``).

Usage:
    python3 tests_jingwen/build_eval_index.py \\
        --root /home/user/jingwen/SpatialGym/logs/<MODEL>_eval_YYYYMMDD_HHMMSS \\
        --model-label "GPT-5.4" \\
        --runs interioragent=/path/to/run_A \\
               internscenes-gen=/path/to/run_B \\
               scenesmith=/path/to/run_C
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def load_summary(run_dir: Path) -> dict:
    path = run_dir / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def fmt_rate(x) -> str:
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else str(x)


def fmt_num(x) -> str:
    if isinstance(x, float):
        return f"{x:.3f}"
    if isinstance(x, int):
        return str(x)
    return str(x)


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True,
                    help="Top-level output dir (contains <dataset>/index.html).")
parser.add_argument("--model-label", type=str, default="Model",
                    help='Display label for title/header, e.g. "GPT-5.4" or "Gemini 2.5 Flash".')
parser.add_argument("--runs", nargs="+", required=True,
                    help="<dataset>=<run_dir> entries, one per dataset.")
args = parser.parse_args()

args.root.mkdir(parents=True, exist_ok=True)

entries: list[tuple[str, Path, dict]] = []
for item in args.runs:
    if "=" not in item:
        raise ValueError(f"Bad --runs entry (expected ds=path): {item!r}")
    ds, run_path = item.split("=", 1)
    run_dir = Path(run_path).resolve()
    entries.append((ds, run_dir, load_summary(run_dir)))

cards: list[str] = []
for ds, run_dir, summary in entries:
    ds_site = args.root / ds / "index.html"
    link = f"{ds}/index.html" if ds_site.exists() else None

    sr = summary.get("success_rate")
    iou = summary.get("avg_fov_iou")
    done_rate = summary.get("done_rate")
    avg_cost = summary.get("avg_cost")
    avg_eff = summary.get("avg_efficiency")
    avg_nact = summary.get("avg_num_actions")

    sr_badge_cls = "sr-none"
    if isinstance(sr, (int, float)):
        if sr >= 0.5:
            sr_badge_cls = "sr-good"
        elif sr > 0.0:
            sr_badge_cls = "sr-mid"
        else:
            sr_badge_cls = "sr-bad"

    link_html = (
        f'<a class="open-btn" href="{link}">Open conversation viewer →</a>'
        if link
        else '<span class="no-site">no viewer found</span>'
    )

    cards.append(f"""
<div class="card">
  <h2>{html.escape(ds)}</h2>
  <div class="run-path">{html.escape(str(run_dir))}</div>
  <div class="stats">
    <div class="stat"><div class="k">success rate</div>
      <div class="v {sr_badge_cls}">{fmt_rate(sr) if sr is not None else '—'}</div></div>
    <div class="stat"><div class="k">avg FOV IoU</div>
      <div class="v">{fmt_num(iou) if iou is not None else '—'}</div></div>
    <div class="stat"><div class="k">done rate</div>
      <div class="v">{fmt_rate(done_rate) if done_rate is not None else '—'}</div></div>
    <div class="stat"><div class="k">avg cost</div>
      <div class="v">{fmt_num(avg_cost) if avg_cost is not None else '—'}</div></div>
    <div class="stat"><div class="k">avg #actions</div>
      <div class="v">{fmt_num(avg_nact) if avg_nact is not None else '—'}</div></div>
    <div class="stat"><div class="k">avg efficiency</div>
      <div class="v">{fmt_num(avg_eff) if avg_eff is not None else '—'}</div></div>
  </div>
  {link_html}
</div>""")

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(args.model_label)} CameraRelocalization evaluation</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#f0f0f0;color:#222;font-family:'Segoe UI',system-ui,sans-serif;font-size:14px;padding:0 0 60px}}
.header{{background:#1a1a2e;color:#eee;padding:22px 32px;margin-bottom:24px}}
.header h1{{font-size:22px;margin-bottom:6px}}
.header .sub{{font-size:12px;color:#aaa}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:18px;padding:0 24px}}
.card{{background:#fff;border:1px solid #ddd;border-radius:10px;padding:18px 20px;
  box-shadow:0 1px 3px rgba(0,0,0,.06);display:flex;flex-direction:column;gap:10px}}
.card h2{{font-size:16px;color:#1a1a2e}}
.run-path{{font-size:11px;color:#888;word-break:break-all;font-family:ui-monospace,monospace}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px 14px;margin:6px 0}}
.stat .k{{font-size:10px;color:#888;text-transform:uppercase;letter-spacing:.5px}}
.stat .v{{font-size:18px;font-weight:600;color:#222}}
.sr-good{{color:#2e7d32}}
.sr-mid{{color:#c77700}}
.sr-bad{{color:#c62828}}
.sr-none{{color:#888}}
.open-btn{{display:inline-block;background:#3949ab;color:#fff;text-decoration:none;
  padding:8px 14px;border-radius:6px;font-size:13px;font-weight:600;align-self:flex-start;
  transition:background .1s}}
.open-btn:hover{{background:#283593}}
.no-site{{font-size:12px;color:#c62828;font-style:italic}}
</style></head><body>
<div class="header">
  <h1>{html.escape(args.model_label)} · CameraRelocalization evaluation</h1>
  <div class="sub">Per-dataset runs with separate Isaac Sim processes (lighting presets don't mix). Click a card to open the full conversation viewer.</div>
</div>
<div class="grid">{"".join(cards)}</div>
</body></html>
"""

out = args.root / "index.html"
out.write_text(page)
print(f"[index] wrote {out}")
rel = str(out).replace("/home/user/", "")
print(f"[index] http://localhost:8889/{rel}")
