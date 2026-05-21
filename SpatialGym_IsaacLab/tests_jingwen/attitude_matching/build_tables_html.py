"""Arrange the rendered table tiles into one browsable HTML page.

Reads ``tables_manifest.json`` (written by ``render_tables.py``) and emits
``index.html`` next to it — tables grouped by dataset, each shown as a labelled
card. Pure-python; rerun any time to tweak the layout without re-rendering.

    python build_tables_html.py --out-dir outputs/tables
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path

_PAGE_CSS = """
body { background:#1a1a1d; color:#e8e8ea; font-family:-apple-system,Segoe UI,Roboto,sans-serif;
       margin:0; padding:32px; }
h1 { font-weight:600; margin:0 0 4px; }
.sub { color:#9a9aa0; margin-bottom:28px; }
h2 { font-weight:600; margin:36px 0 4px; border-bottom:1px solid #3a3a40; padding-bottom:6px; }
.ds-note { color:#9a9aa0; font-size:13px; margin-bottom:16px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:18px; }
.card { background:#242428; border:1px solid #3a3a40; border-radius:10px; overflow:hidden; }
.card img { width:100%; display:block; background:#000; aspect-ratio:1/1; object-fit:cover; }
.cap { padding:9px 11px; font-size:13px; line-height:1.5; }
.cat { font-weight:600; color:#fff; }
.meta { color:#9a9aa0; font-size:12px; }
.fail { padding:40px 11px; text-align:center; color:#ff8080; font-size:12px;
        background:#2a2222; }
"""


def build_html(out_dir: Path) -> Path:
    manifest = json.loads((out_dir / "tables_manifest.json").read_text(encoding="utf-8"))
    tables = manifest["tables"]

    by_ds: dict[str, list[dict]] = {}
    for t in tables:
        by_ds.setdefault(t["dataset"], []).append(t)

    n_ok = sum(t["status"] == "ok" for t in tables)
    parts: list[str] = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>SpatialGym — Dataset Tables</title>",
        f"<style>{_PAGE_CSS}</style></head><body>",
        "<h1>Dataset Tables</h1>",
        f"<div class='sub'>{n_ok}/{len(tables)} tables rendered · "
        f"{manifest['render_res']}px · rendering_mode="
        f"{html.escape(str(manifest.get('rendering_mode', '?')))} · "
        f"uniform-scaled to {manifest['target_extent']} m max extent</div>",
    ]

    for dataset in sorted(by_ds):
        items = by_ds[dataset]
        cats = Counter(t["category"] for t in items)
        cat_str = ", ".join(f"{c}×{n}" for c, n in sorted(cats.items()))
        parts.append(f"<h2>{html.escape(dataset)} — {len(items)} tables</h2>")
        parts.append(f"<div class='ds-note'>{html.escape(cat_str)}</div>")
        parts.append("<div class='grid'>")
        for t in items:
            cat = html.escape(t["category"])
            scene = html.escape(t["scene_id"])
            if t["status"] == "ok":
                media = f"<img src='{html.escape(t['tile'])}' loading='lazy'>"
            else:
                media = f"<div class='fail'>{html.escape(t['status'])}</div>"
            parts.append(
                f"<div class='card'>{media}<div class='cap'>"
                f"<span class='cat'>{cat}</span><br>"
                f"<span class='meta'>{scene}</span></div></div>"
            )
        parts.append("</div>")

    parts.append("</body></html>")
    out_path = out_dir / "index.html"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the tables HTML page.")
    parser.add_argument(
        "--out-dir", type=str,
        default=str(Path(__file__).resolve().parent / "outputs/tables"),
        help="Directory holding tables_manifest.json + tiles/.",
    )
    args = parser.parse_args()
    out_path = build_html(Path(args.out_dir).resolve())
    rel = str(out_path).replace("/home/user/", "")
    print(f"[build_tables_html] wrote {out_path}")
    print(f"[build_tables_html] view at  http://localhost:8889/{rel}")


if __name__ == "__main__":
    main()
