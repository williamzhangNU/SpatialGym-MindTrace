"""Generate an HTML viewer showing the full agent conversation for a saved run.

Reads conversations.jsonl + summary.json + images/ from a run directory and
produces a single index.html that shows:
  - System prompt (expandable)
  - Every turn: user message text & images inline, then model response text
  - Episode outcome (success / fail, BFS distance)

Usage:
    python generate_eval_website.py --run-dir /path/to/run_XXXX
    python generate_eval_website.py --run-dir /path/to/run_XXXX --out-dir /tmp/website
    python generate_eval_website.py --latest --log-dir /path/to/logs
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def find_latest_run(log_dir: Path, task: str = "SpatialGym-CameraRelocalization-v0") -> Path | None:
    task_safe = task.replace("/", "_")
    runs = sorted(log_dir.glob(f"{task_safe}/*/run_*"))
    return runs[-1] if runs else None


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _render_content(content: list[dict], is_user: bool) -> str:
    """Render a content list (text + image items) to HTML fragments."""
    parts: list[str] = []
    for item in content:
        if item.get("type") == "text":
            txt = item.get("text", "")
            parts.append(f'<span class="msg-text">{_esc(txt)}</span>')
        elif item.get("type") == "image":
            path = item.get("path", "")
            if path:
                parts.append(f'<img class="msg-img" src="{path}" loading="lazy">')
    return " ".join(parts)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


def build_episode_html(env_id: int, conv: dict, metrics: dict | None) -> str:
    messages = conv.get("messages", [])

    success = bool(metrics.get("success", False)) if metrics else False
    bfs_dist = metrics.get("bfs_distance", "?") if metrics else "?"
    action_seq = metrics.get("action_sequence", []) if metrics else []
    fov_iou = metrics.get("fov_iou") if metrics else None
    total_cost = metrics.get("total_cost") if metrics else None
    submitted_done = metrics.get("submitted_done", False) if metrics else False

    badge_cls = "badge-ok" if success else "badge-fail"
    badge_txt = "SUCCESS" if success else "FAIL"

    fov_iou_str = f"{fov_iou:.3f}" if isinstance(fov_iou, (int, float)) else "—"
    cost_str = str(total_cost) if total_cost is not None else "—"
    done_str = "✓" if submitted_done else "✗"

    system_prompt = ""
    turns: list[tuple[str, list[dict]]] = []  # (role, content)

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", [])
        if role == "system":
            system_prompt = " ".join(c.get("text", "") for c in content if c.get("type") == "text")
        else:
            turns.append((role, content))

    # Build turn rows: group consecutive user+assistant pairs
    turn_rows: list[str] = []
    i = 0
    step = 0
    while i < len(turns):
        role, content = turns[i]
        if role == "user":
            user_html = _render_content(content, is_user=True)
            asst_html = ""
            if i + 1 < len(turns) and turns[i + 1][0] == "assistant":
                asst_texts = [c.get("text", "") for c in turns[i + 1][1] if c.get("type") == "text"]
                asst_html = _esc(" ".join(asst_texts).strip())
                i += 2
            else:
                i += 1

            turn_rows.append(f"""
<div class="turn">
  <div class="turn-header">Turn {step}</div>
  <div class="turn-user"><span class="role-label user-label">User →</span> {user_html}</div>
  {'<div class="turn-asst"><span class="role-label asst-label">Model ←</span> <span class="asst-text">' + asst_html + '</span></div>' if asst_html else ''}
</div>""")
            step += 1
        else:
            i += 1

    sys_id = f"sys-{env_id}"
    action_str = " → ".join(action_seq) if action_seq else "—"

    return f"""
<div class="episode">
  <div class="ep-header">
    <span class="ep-title">Env {env_id}</span>
    <span class="badge {badge_cls}">{badge_txt}</span>
    <span class="ep-meta">FOV IoU: <b>{fov_iou_str}</b> &nbsp;|&nbsp; done: {done_str} &nbsp;|&nbsp; BFS: {bfs_dist} &nbsp;|&nbsp; Cost: {cost_str} &nbsp;|&nbsp; Steps: {step - 1}</span>
  </div>
  <div class="ep-actions">Actions: <code>{action_str}</code></div>

  <details class="sys-details">
    <summary>System prompt</summary>
    <div class="sys-body">{_esc(system_prompt)}</div>
  </details>

  <div class="turns">
    {"".join(turn_rows)}
  </div>
</div>"""


def generate_html(episodes: list[str], summary: dict, out_dir: Path, task: str) -> None:
    n_ep = summary.get("n_episodes", len(episodes))

    def _fmt_pct(k: str) -> str:
        v = summary.get(k)
        return f"{v*100:.1f}%" if isinstance(v, (int, float)) else "—"

    def _fmt_num(k: str, prec: int = 3) -> str:
        v = summary.get(k)
        return f"{v:.{prec}f}" if isinstance(v, (int, float)) else "—"

    sr_str = _fmt_pct("success_rate")
    iou_str = _fmt_num("avg_fov_iou")
    cost_str = _fmt_num("avg_cost", 1)
    done_str = _fmt_pct("done_rate")
    eff_str = _fmt_num("avg_efficiency")
    nact_str = _fmt_num("avg_num_actions", 1)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SpatialGym — Camera Relocalization Full Conversation</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#f0f0f0;color:#222;font-family:'Segoe UI',system-ui,sans-serif;font-size:14px;padding-bottom:60px}}
.header{{background:#1a1a2e;color:#eee;padding:18px 30px;margin-bottom:20px}}
.header h1{{font-size:20px;margin-bottom:4px}}
.header .stats{{font-size:12px;color:#aaa}}

/* Grid: episodes side-by-side */
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:18px;padding:0 20px}}

.episode{{background:#fff;border:1px solid #ddd;border-radius:8px;overflow:hidden;
  display:flex;flex-direction:column;min-width:0}}
.ep-header{{display:flex;align-items:center;gap:10px;padding:12px 14px;border-bottom:1px solid #eee;background:#fafafa;flex-wrap:wrap}}
.ep-title{{font-size:15px;font-weight:600}}
.ep-meta{{font-size:11px;color:#888;margin-left:auto}}
.ep-actions{{padding:6px 14px;font-size:11px;color:#555;background:#f5f5f5;border-bottom:1px solid #eee;word-break:break-all}}
.ep-actions code{{font-size:11px;color:#c0392b}}
.badge{{padding:2px 9px;border-radius:12px;font-size:11px;font-weight:700}}
.badge-ok{{background:#d4edda;color:#155724}}
.badge-fail{{background:#f8d7da;color:#721c24}}

.sys-details{{margin:10px 14px}}
.sys-details summary{{cursor:pointer;font-size:11px;color:#666;font-weight:600;padding:3px 0}}
.sys-body{{background:#f0f0f0;border-radius:4px;padding:8px 12px;font-size:11px;
  color:#444;white-space:pre-wrap;margin-top:5px;line-height:1.5;max-height:160px;overflow-y:auto}}

.turns{{padding:10px 14px 14px;overflow-y:auto;max-height:75vh}}
.turn{{border:1px solid #e8e8e8;border-radius:6px;margin-bottom:10px;overflow:hidden}}
.turn-header{{background:#e8eaf6;font-size:10px;font-weight:700;padding:4px 10px;color:#3949ab}}
.turn-user{{padding:10px 12px;display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start;
  border-bottom:1px solid #f0f0f0;background:#fdfdfd}}
.turn-asst{{padding:10px 12px;background:#fffde7;display:flex;align-items:flex-start;gap:8px}}
.role-label{{font-size:10px;font-weight:700;border-radius:3px;padding:2px 6px;white-space:nowrap;flex-shrink:0}}
.user-label{{background:#e3f2fd;color:#1565c0}}
.asst-label{{background:#e8f5e9;color:#2e7d32}}
.msg-text{{font-size:13px;color:#333;line-height:1.5}}
.msg-img{{height:180px;width:auto;border-radius:4px;border:2px solid #90caf9;
  cursor:pointer;transition:transform .1s}}
.msg-img:hover{{transform:scale(1.03)}}
.asst-text{{font-size:13px;color:#1b5e20;font-weight:600}}
</style>
</head>
<body>
<div class="header">
  <h1>SpatialGym — Camera Relocalization: Full Agent Conversation</h1>
  <div class="stats">Task: {task} &nbsp;|&nbsp; Episodes: {n_ep} &nbsp;|&nbsp; Success: <b>{sr_str}</b> &nbsp;|&nbsp; avg FOV IoU: <b>{iou_str}</b> &nbsp;|&nbsp; done rate: {done_str} &nbsp;|&nbsp; avg cost: {cost_str} &nbsp;|&nbsp; avg #actions: {nact_str} &nbsp;|&nbsp; avg efficiency (succ): {eff_str}</div>
</div>
<div class="grid">{"".join(episodes)}</div>
</body>
</html>"""

    (out_dir / "index.html").write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate full-conversation HTML viewer from an evaluate.py run.",
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--task", type=str, default="SpatialGym-CameraRelocalization-v0")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir
    if run_dir is None and args.latest:
        run_dir = find_latest_run(args.log_dir.resolve(), args.task)
    if run_dir is None:
        print("Specify --run-dir or --latest")
        return

    run_dir = run_dir.resolve()
    out_dir = (args.out_dir or run_dir / "website").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy images
    src_img = run_dir / "images"
    dst_img = out_dir / "images"
    if src_img.exists() and src_img != dst_img:
        if dst_img.exists():
            shutil.rmtree(dst_img)
        shutil.copytree(src_img, dst_img)

    convs = load_jsonl(run_dir / "conversations.jsonl")
    per_env = load_jsonl(run_dir / "per_env_metrics.jsonl")
    summary = load_json(run_dir / "summary.json")

    print(f"Loaded {len(convs)} conversations, summary: {summary}")

    ep_htmls: list[str] = []
    for i, conv in enumerate(convs):
        metrics = per_env[i] if i < len(per_env) else None
        ep_htmls.append(build_episode_html(i, conv, metrics))

    generate_html(ep_htmls, summary, out_dir, task=args.task)

    rel = str(out_dir).replace("/home/user/", "")
    print(f"\nWebsite: {out_dir}/index.html")
    print(f"  → http://localhost:8889/{rel}/index.html")


if __name__ == "__main__":
    main()
