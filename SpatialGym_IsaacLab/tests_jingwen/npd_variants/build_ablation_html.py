"""Build one combined, tabbed HTML for the NPD text-only ablation.

Consumes the ``runs_index.jsonl`` written by ``run_npd_variants.sh`` (one line
per ``(variant, dataset, difficulty)`` run) and emits a single self-contained
page:

  - top: overall results — success rate per variant × dataset × difficulty,
    plus a per-variant roll-up;
  - per-task case studies, switchable by variant / dataset / difficulty tabs.
    The variant ``all`` tab stacks V0/V1/V2 for the chosen dataset+difficulty
    so the paired V0→V1→V2 difference on the same task is visible at a glance.

Experimental — lives under ``tests_jingwen/``, never shipped.

Usage:
    python build_ablation_html.py --index <runs_index.jsonl> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

VARIANTS = ["v0", "v1", "v2"]
DATASETS = ["interioragent", "internscenes-gen", "scenesmith"]
DIFFS = [1, 2, 3]
MAX_STEP_RATIO = 0.85  # max_step = ceil(MAX_STEP_RATIO * L_demo)

VARIANT_LABEL = {
    "v0": "V0 baseline — demo images + view image",
    "v1": "V1 demo-text — text demo + view image",
    "v2": "V2 pure-text — text demo, no images",
}

META_FIELDS = [  # (key, label)
    ("score", "score"), ("steps", "steps"), ("L_opt", "L_opt"),
    ("L_demo", "L_demo"), ("turns", "turns"),
]


def corrected(m: dict) -> dict:
    """Apply the step-budget truncation the env's per-turn check misses.

    The env checks ``truncated`` once per turn (``_get_dones``), so a single
    multi-action turn can overshoot ``max_step = ceil(0.85 * L_demo)``. Because
    ``step_states`` stops counting once the goal is entered, the logged
    ``steps`` equals the step count at goal entry — so ``steps > max_step``
    means the goal was only reached *after* the budget was exhausted, which a
    correct truncation would have failed. Re-derivable from logs, no re-run.
    """
    L_demo = int(m.get("L_demo", 0) or 0)
    steps = int(m.get("steps", 0) or 0)
    max_step = math.ceil(MAX_STEP_RATIO * L_demo) if L_demo else 0
    over = max_step > 0 and steps > max_step
    succ = bool(m.get("success", False)) and not over
    return {
        "success": succ,
        "score": (float(m.get("score", 0.0) or 0.0) if succ else 0.0),
        "overshot": over,
        "max_step": max_step,
        "orig_success": bool(m.get("success", False)),
    }


# -- IO helpers ----------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def esc(s: object) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace("\n", "<br>"))


def fmt(v: object) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


# -- Rendering -----------------------------------------------------------------

def render_content(content: list[dict], tag: str) -> str:
    """Render a message content list (text + image items) to HTML."""
    parts: list[str] = []
    for item in content:
        if item.get("type") == "text":
            parts.append(f'<span class="msg-text">{esc(item.get("text", ""))}</span>')
        elif item.get("type") == "image":
            p = item.get("path", "")
            if p:
                name = p.rsplit("/", 1)[-1]
                parts.append(f'<img class="msg-img" src="imgs/{tag}/{name}" loading="lazy">')
    return " ".join(parts)


def render_episode(conv: dict, metric: dict, tag: str, variant: str,
                   env_id: int) -> str:
    """One episode card: header + collapsible system prompt + turn-by-turn."""
    c = corrected(metric)
    success = c["success"]
    if c["overshot"] and c["orig_success"]:
        badge_cls, badge_txt = "trunc", "TRUNCATED"
    else:
        badge_cls = "ok" if success else "fail"
        badge_txt = "SUCCESS" if success else "FAIL"

    parts = []
    for key, label in META_FIELDS:
        v = c["score"] if key == "score" else metric.get(key)
        parts.append(f"{label}: <b>{fmt(v)}</b>")
    if c["overshot"]:
        parts.append(
            f'<span class="ovwarn">&#9888; steps {metric.get("steps")} '
            f'&gt; budget {c["max_step"]}</span>'
        )
    meta = " &nbsp;|&nbsp; ".join(parts)

    system_prompt = ""
    turns: list[tuple[str, list[dict]]] = []
    for msg in conv.get("messages", []):
        role = msg.get("role", "")
        content = msg.get("content", [])
        if role == "system":
            system_prompt = " ".join(
                c.get("text", "") for c in content if c.get("type") == "text"
            )
        else:
            turns.append((role, content))

    rows: list[str] = []
    i = step = 0
    while i < len(turns):
        role, content = turns[i]
        if role != "user":
            i += 1
            continue
        user_html = render_content(content, tag)
        asst_html = ""
        if i + 1 < len(turns) and turns[i + 1][0] == "assistant":
            asst_txt = " ".join(
                c.get("text", "") for c in turns[i + 1][1]
                if c.get("type") == "text"
            ).strip()
            asst_html = esc(asst_txt)
            i += 2
        else:
            i += 1
        asst_block = (
            f'<div class="t-asst"><span class="rl asst">Model</span>'
            f'<span class="atext">{asst_html}</span></div>' if asst_html else ""
        )
        rows.append(
            f'<div class="turn"><div class="th">Turn {step}</div>'
            f'<div class="t-user"><span class="rl user">User</span> {user_html}</div>'
            f'{asst_block}</div>'
        )
        step += 1

    return (
        f'<div class="epcard" data-variant="{variant}">'
        f'<div class="ep-h"><span class="vlab">{esc(VARIANT_LABEL[variant])}</span>'
        f'<span class="badge {badge_cls}">{badge_txt}</span>'
        f'<span class="ep-meta">scene {env_id} &nbsp;|&nbsp; {meta}</span></div>'
        f'<details class="sys"><summary>System prompt</summary>'
        f'<div class="sysb">{esc(system_prompt)}</div></details>'
        f'<div class="turns">{"".join(rows)}</div></div>'
    )


def render_missing(variant: str) -> str:
    return (
        f'<div class="epcard" data-variant="{variant}">'
        f'<div class="ep-h"><span class="vlab">{esc(VARIANT_LABEL[variant])}</span>'
        f'<span class="badge fail">NO RUN</span></div>'
        f'<div class="turns"><i>run missing for this slice</i></div></div>'
    )


# -- Page assembly -------------------------------------------------------------

STYLE = """
*{box-sizing:border-box;margin:0;padding:0}
body{background:#f0f0f0;color:#222;font-family:'Segoe UI',system-ui,sans-serif;
  font-size:14px;padding-bottom:60px}
.header{background:#1a1a2e;color:#eee;padding:18px 30px}
.header h1{font-size:20px;margin-bottom:4px}
.header .sub{font-size:12px;color:#aaa}
.section{background:#fff;margin:18px 20px;border:1px solid #ddd;border-radius:8px;padding:16px 20px}
.section h2{font-size:16px;margin-bottom:12px;border-left:4px solid #3949ab;padding-left:10px}
.section h3{font-size:13px;margin:16px 0 6px;color:#444}
.note{font-size:12px;color:#555;background:#fffbe6;border:1px solid #f0e0a0;
  border-radius:5px;padding:8px 12px;margin:6px 0 4px;line-height:1.5}
.note code{background:#eee;padding:1px 4px;border-radius:3px;font-size:11px}
table{border-collapse:collapse;font-size:13px;margin-top:6px}
th,td{border:1px solid #ddd;padding:5px 12px;text-align:center}
th{background:#f5f5f5}
.rollup{margin-top:12px;font-size:13px}
.rollup b{font-size:15px}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
.tabs .lbl{font-size:11px;color:#888;font-weight:700;align-self:center;
  text-transform:uppercase;margin-right:4px}
.tab{padding:6px 14px;border:1px solid #ccc;border-radius:6px;background:#f7f7f7;
  cursor:pointer;font-size:13px}
.tab.active{background:#3949ab;color:#fff;border-color:#3949ab;font-weight:600}
.tab.vart.active{background:#2563eb;border-color:#2563eb}
.panel{padding:4px 0}
.taskhdr{background:#eef;border-radius:6px;padding:8px 12px;margin:14px 0 8px;
  font-size:13px;font-weight:600}
.taskhdr .overlay{display:block;max-height:340px;width:auto;margin:8px 0 4px;
  border:1px solid #bbb;border-radius:4px;background:#181820}
.taskhdr .taskgeo{font-size:11px;color:#555;font-weight:400}
.taskhdr .ovlegend{font-size:10px;color:#777;font-weight:400;margin-bottom:2px}
.epcard{background:#fff;border:1px solid #ddd;border-radius:8px;margin-bottom:14px;
  overflow:hidden}
.ep-h{display:flex;align-items:center;gap:10px;padding:10px 14px;background:#fafafa;
  border-bottom:1px solid #eee;flex-wrap:wrap}
.vlab{font-size:13px;font-weight:600}
.ep-meta{font-size:11px;color:#888;margin-left:auto}
.badge{padding:2px 9px;border-radius:12px;font-size:11px;font-weight:700}
.badge.ok{background:#d4edda;color:#155724}
.badge.fail{background:#f8d7da;color:#721c24}
.badge.trunc{background:#fff3cd;color:#856404}
.ovwarn{color:#c0392b;font-weight:700}
.sys{margin:8px 14px}
.sys summary{cursor:pointer;font-size:11px;color:#666;font-weight:600}
.sysb{background:#f0f0f0;border-radius:4px;padding:8px 12px;font-size:11px;
  color:#444;white-space:pre-wrap;margin-top:5px;line-height:1.5;
  max-height:160px;overflow-y:auto}
.turns{padding:8px 14px 14px}
.turn{border:1px solid #e8e8e8;border-radius:6px;margin-bottom:9px;overflow:hidden}
.th{background:#e8eaf6;font-size:10px;font-weight:700;padding:4px 10px;color:#3949ab}
.t-user{padding:9px 12px;display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start;
  border-bottom:1px solid #f0f0f0;background:#fdfdfd}
.t-asst{padding:9px 12px;background:#fffde7;display:flex;gap:8px;align-items:flex-start}
.rl{font-size:10px;font-weight:700;border-radius:3px;padding:2px 6px;flex-shrink:0}
.rl.user{background:#e3f2fd;color:#1565c0}
.rl.asst{background:#e8f5e9;color:#2e7d32}
.msg-text{font-size:13px;color:#333;line-height:1.5}
.msg-img{height:170px;width:auto;border-radius:4px;border:2px solid #90caf9}
.atext{font-size:13px;color:#1b5e20;font-weight:600}
"""

SCRIPT = """
var aV='v0', aD='interioragent', aDiff='1';
function apply(){
  document.querySelectorAll('.panel').forEach(function(p){
    p.style.display=(p.dataset.ds===aD && p.dataset.diff===aDiff)?'':'none';
  });
  document.querySelectorAll('.epcard').forEach(function(c){
    c.style.display=(aV==='all'||c.dataset.variant===aV)?'':'none';
  });
  document.querySelectorAll('.tab.vart').forEach(function(t){
    t.classList.toggle('active',t.dataset.v===aV);});
  document.querySelectorAll('.tab.dst').forEach(function(t){
    t.classList.toggle('active',t.dataset.d===aD);});
  document.querySelectorAll('.tab.dft').forEach(function(t){
    t.classList.toggle('active',t.dataset.f===aDiff);});
}
function setV(v){aV=v;apply();}
function setD(d){aD=d;apply();}
function setDiff(f){aDiff=f;apply();}
window.addEventListener('DOMContentLoaded',apply);
"""


def build(index_path: Path, out_dir: Path) -> None:
    runs = load_jsonl(index_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # (variant, ds, diff) -> {convs, metrics, summary, tag}
    data: dict[tuple, dict] = {}
    for r in runs:
        variant, ds, diff = r["variant"], r["dataset"], int(r["difficulty"])
        rd = Path(r["run_dir"])
        tag = f"{variant}_{ds}_d{diff}"
        src_img = rd / "images"
        if src_img.exists():
            dst = out_dir / "imgs" / tag
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src_img, dst)
        data[(variant, ds, diff)] = {
            "convs": load_jsonl(rd / "conversations.jsonl"),
            "metrics": load_jsonl(rd / "per_env_metrics.jsonl"),
            "summary": load_json(rd / "summary.json"),
            "tag": tag,
        }

    # Per-task walkable-grid overlays (optional — produced by
    # render_task_overlays.py into out_dir/pairs_resolved.json + overlays/).
    pairs_idx: dict[tuple, dict] = {}
    pr = out_dir / "pairs_resolved.json"
    if pr.exists():
        for rec in json.loads(pr.read_text()):
            pairs_idx[(rec["dataset"], int(rec["difficulty"]), int(rec["env"]))] = rec

    # -- overall results --
    # Metrics aggregated from per_env_metrics (the per-episode source of
    # truth) — success is binary, but score / path_eff / turn_eff carry the
    # nuance success_rate alone drops (a goal reached with extra steps is
    # success=1 yet score<1).
    METRICS = [
        ("success", "success rate"), ("score", "avg score"),
        ("path_eff", "avg path_eff"), ("turn_eff", "avg turn_eff"),
        ("steps", "avg steps"), ("turns", "avg turns"),
    ]

    def _agg(ms: list[dict]) -> dict:
        n = len(ms)
        if not n:
            return {k: 0.0 for k, _ in METRICS}
        out = {}
        for k, _ in METRICS:
            if k in ("success", "score"):  # truncation-corrected
                vals = [float(corrected(m)[k]) for m in ms]
            else:
                vals = [float(m.get(k, 0) or 0) for m in ms]
            out[k] = sum(vals) / n
        return out

    # per-variant table — aggregated over all 18 episodes
    pv_head = "".join(f"<th>{lbl}</th>" for _, lbl in METRICS)
    pv_rows = []
    for v in VARIANTS:
        ms = [m for ds in DATASETS for d in DIFFS
              for m in data.get((v, ds, d), {}).get("metrics", [])]
        a = _agg(ms)
        tds = "".join(f"<td>{a[k]:.3f}</td>" for k, _ in METRICS)
        pv_rows.append(f"<tr><td><b>{v.upper()}</b> (n={len(ms)})</td>{tds}</tr>")
    pv_table = (f'<table><tr><th>variant</th>{pv_head}</tr>'
                f'{"".join(pv_rows)}</table>')

    # per-(dataset, difficulty) grid — success rate / avg score per cell
    head = "".join(f"<th>{v.upper()}</th>" for v in VARIANTS)
    rows = []
    for ds in DATASETS:
        for d in DIFFS:
            cells = []
            for v in VARIANTS:
                a = _agg(data.get((v, ds, d), {}).get("metrics", []))
                cells.append(
                    f'<td>{a["success"]:.2f} / {a["score"]:.2f}</td>'
                )
            rows.append(f"<tr><td>{ds}</td><td>d{d}</td>{''.join(cells)}</tr>")
    grid = (f'<table><tr><th>dataset</th><th>diff</th>{head}</tr>'
            f'{"".join(rows)}</table>')

    # -- per-task panels --
    panels = []
    for ds in DATASETS:
        for d in DIFFS:
            # how many scenes/episodes — from any present variant run
            n_scenes = 0
            for v in VARIANTS:
                n_scenes = max(n_scenes, len(data.get((v, ds, d), {}).get("convs", [])))
            cards = []
            for env_id in range(n_scenes):
                rec = pairs_idx.get((ds, d, env_id))
                if rec:
                    geo = (
                        f'init={rec["init"]} · waypoint={rec["waypoint"]} · '
                        f'goal={rec["goal"]} · L_opt={rec["L_opt"]} · '
                        f'L_demo={rec["L_demo"]}'
                    )
                    overlay = (
                        '<div class="ovlegend">walkable (gray) · BFS corridor '
                        '(yellow) · demo path (blue) · S (green) · waypoint '
                        '(pink) · G (red)</div>'
                        f'<img class="overlay" src="{rec["overlay"]}" loading="lazy">'
                        f'<div class="taskgeo">{esc(geo)}</div>'
                    )
                else:
                    overlay = ""
                cards.append(
                    f'<div class="taskhdr">Task — {ds} / scene {env_id} / d{d}'
                    f'{overlay}</div>'
                )
                for v in VARIANTS:
                    run = data.get((v, ds, d))
                    if not run or env_id >= len(run["convs"]):
                        cards.append(render_missing(v))
                        continue
                    conv = run["convs"][env_id]
                    metric = (run["metrics"][env_id]
                              if env_id < len(run["metrics"]) else {})
                    cards.append(
                        render_episode(conv, metric, run["tag"], v, env_id)
                    )
            panels.append(
                f'<div class="panel" data-ds="{ds}" data-diff="{d}">'
                f'{"".join(cards)}</div>'
            )

    variant_tabs = (
        '<span class="lbl">Variant</span>'
        + "".join(
            f'<span class="tab vart" data-v="{v}" onclick="setV(\'{v}\')">'
            f'{v.upper()}</span>' for v in VARIANTS
        )
        + '<span class="tab vart" data-v="all" onclick="setV(\'all\')">all (stacked)</span>'
    )
    dataset_tabs = (
        '<span class="lbl">Dataset</span>'
        + "".join(
            f'<span class="tab dst" data-d="{ds}" onclick="setD(\'{ds}\')">'
            f'{ds}</span>' for ds in DATASETS
        )
    )
    diff_tabs = (
        '<span class="lbl">Difficulty</span>'
        + "".join(
            f'<span class="tab dft" data-f="{d}" onclick="setDiff(\'{d}\')">'
            f'd{d}</span>' for d in DIFFS
        )
    )

    html = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">'
        '<title>NPD text-only ablation</title><style>' + STYLE + '</style></head>'
        '<body>'
        '<div class="header"><h1>NPD text-only ablation — V0 / V1 / V2</h1>'
        '<div class="sub">V0 baseline · V1 demo-as-text · V2 pure-text (no images)'
        '</div></div>'
        '<div class="section"><h2>Overall results</h2>'
        '<div class="note">success / score are <b>truncation-corrected</b>: the '
        'env checks the step budget only once per turn, so a multi-action turn '
        'can overshoot <code>max_step = ceil(0.85 &middot; L_demo)</code>. An '
        'episode that reaches the goal only after exceeding its budget is '
        'counted as a fail here (flagged <span class="badge trunc">TRUNCATED'
        '</span> in its card). path_eff / turn_eff / steps / turns are raw.'
        '</div>'
        '<h3>Per-variant — aggregated over all 18 tasks (n = episodes)</h3>'
        + pv_table
        + '<h3>Per (dataset, difficulty) slice — success rate / avg score</h3>'
        + grid
        + '</div>'
        '<div class="section"><h2>Per-task case studies</h2>'
        '<div class="tabs">' + variant_tabs + '</div>'
        '<div class="tabs">' + dataset_tabs + '</div>'
        '<div class="tabs">' + diff_tabs + '</div>'
        + "".join(panels)
        + '</div>'
        '<script>' + SCRIPT + '</script>'
        '</body></html>'
    )
    (out_dir / "index.html").write_text(html)
    print(f"Wrote {out_dir / 'index.html'}  ({len(runs)} runs)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, required=True,
                    help="runs_index.jsonl from run_npd_variants.sh")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build(args.index.resolve(), args.out_dir.resolve())


if __name__ == "__main__":
    main()
