"""Build a single self-contained index.html viewer for this trajectory package."""

from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).parent


def code(obj: object) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, indent=2, ensure_ascii=False)
    return f'<pre class="code">{html.escape(s)}</pre>'


def render_text_block(text: str) -> str:
    # Preserve newlines, escape HTML.
    return f'<div class="text-block">{html.escape(text)}</div>'


def render_message(idx: int, msg: dict) -> str:
    role = msg["role"]
    badge_cls = {"system": "sys", "user": "usr", "assistant": "asst"}[role]
    blocks: list[str] = []
    for blk in msg.get("content", []):
        t = blk.get("type")
        if t == "text":
            blocks.append(render_text_block(blk["text"]))
        elif t == "image":
            p = blk.get("path", "")
            blocks.append(f'<img class="conv-img" src="{html.escape(p)}" alt="{html.escape(p)}">')
    body = "\n".join(blocks)
    return (
        f'<div class="msg msg-{badge_cls}">'
        f'<div class="msg-head"><span class="badge {badge_cls}">{role}</span>'
        f'<span class="msg-idx">message #{idx}</span></div>'
        f'<div class="msg-body">{body}</div></div>'
    )


def render_traj_table(traj: list[dict]) -> str:
    cols = ["turn", "raw_text", "parsed_action", "reward",
            "terminated", "truncated", "success", "extras"]
    rows = []
    for step in traj:
        row = []
        for c in cols:
            v = step.get(c)
            cell = (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                    else html.escape(str(v)))
            row.append(f"<td>{cell}</td>")
        rows.append(f"<tr>{''.join(row)}</tr>")
    head = "".join(f"<th>{c}</th>" for c in cols)
    return f'<table class="traj"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def render_image_grid() -> str:
    imgs = sorted((HERE / "images").glob("env0_t*_*.png"),
                  key=lambda p: (int(p.stem.split("_t")[1].split("_")[0]),
                                 int(p.stem.split("_")[-1])))
    tiles = []
    for p in imgs:
        stem = p.stem  # env0_t3_1
        turn = stem.split("_t")[1].split("_")[0]
        slot = stem.rsplit("_", 1)[-1]
        # At turn 0 the user msg holds [GOAL_text, GOAL_img, CURRENT_text, CURRENT_img, …]
        # so slot 1 = GOAL, slot 3 = CURRENT. From turn 1+ each msg holds one image:
        # [CURRENT_text, CURRENT_img, …] → slot 1 = CURRENT.
        if turn == "0":
            slot_lbl = {"1": "GOAL", "3": "CURRENT (initial)"}.get(slot, f"slot {slot}")
        else:
            slot_lbl = "CURRENT" if slot == "1" else f"slot {slot}"
        tiles.append(
            f'<figure class="tile"><img src="images/{p.name}" alt="{p.name}">'
            f'<figcaption>turn {turn} · {slot_lbl}<br><code>{p.name}</code></figcaption></figure>'
        )
    return f'<div class="grid">{"".join(tiles)}</div>'


def main() -> None:
    metadata = json.loads((HERE / "metadata.json").read_text())
    per_env = json.loads((HERE / "per_env_metrics.json").read_text())
    run_summary = json.loads((HERE / "run_summary.json").read_text())
    readme = (HERE / "README.md").read_text()

    traj = json.loads((HERE / "trajectory.jsonl").read_text().strip().splitlines()[0])
    conv = json.loads((HERE / "conversation.jsonl").read_text().strip().splitlines()[0])

    goal = metadata["episode_info"]["per_env"][0]
    actions = " → ".join(per_env["action_sequence"])

    css = """
    :root { --bg:#13151a; --panel:#1c1f27; --panel2:#252934; --fg:#e4e6eb;
            --muted:#9aa3b2; --acc:#5da4ff; --ok:#3ecf8e; --warn:#f1c40f;
            --usr:#3a9b6e; --asst:#5da4ff; --sys:#8a6dff; }
    * { box-sizing:border-box; }
    body { font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
           background:var(--bg); color:var(--fg); margin:0; padding:0; line-height:1.55; }
    header { background:linear-gradient(180deg,#1c1f27,#13151a); padding:32px 40px 20px;
             border-bottom:1px solid #2a2f3a; position:sticky; top:0; z-index:10; }
    header h1 { margin:0 0 8px; font-size:24px; }
    header .sub { color:var(--muted); font-size:14px; }
    nav { margin-top:14px; display:flex; gap:18px; flex-wrap:wrap; }
    nav a { color:var(--acc); text-decoration:none; font-size:14px; }
    nav a:hover { text-decoration:underline; }
    main { padding:28px 40px; max-width:1280px; margin:0 auto; }
    section { background:var(--panel); border:1px solid #2a2f3a; border-radius:8px;
              padding:22px 26px; margin-bottom:24px; }
    section h2 { margin:0 0 14px; font-size:18px; border-bottom:1px solid #2a2f3a; padding-bottom:8px; }
    .kvs { display:grid; grid-template-columns:auto 1fr; gap:6px 18px; font-size:14px; }
    .kvs dt { color:var(--muted); }
    .kvs dd { margin:0; }
    .summary-line { font-size:15px; margin:8px 0; }
    .summary-line .ok { color:var(--ok); font-weight:600; }
    .summary-line code { background:var(--panel2); padding:2px 6px; border-radius:4px; }
    pre.code { background:var(--panel2); padding:14px 16px; border-radius:6px;
               overflow-x:auto; font-size:12.5px; line-height:1.5; margin:0; }
    pre.readme { background:var(--panel2); padding:14px 16px; border-radius:6px;
                 overflow-x:auto; font-size:13px; line-height:1.6; margin:0;
                 white-space:pre-wrap; font-family:inherit; }
    table.traj { width:100%; border-collapse:collapse; font-size:12.5px; }
    table.traj th, table.traj td { padding:8px 10px; border-bottom:1px solid #2a2f3a;
                                   text-align:left; vertical-align:top; }
    table.traj th { background:var(--panel2); color:var(--muted); font-weight:600; }
    table.traj td { font-family:'SFMono-Regular',Consolas,monospace; }
    .msg { background:var(--panel2); border-radius:6px; padding:14px 16px; margin-bottom:14px;
           border-left:3px solid #444; }
    .msg-sys  { border-left-color:var(--sys); }
    .msg-usr  { border-left-color:var(--usr); }
    .msg-asst { border-left-color:var(--asst); }
    .msg-head { display:flex; gap:12px; align-items:center; margin-bottom:10px; }
    .badge { font-size:11px; padding:2px 8px; border-radius:3px; font-weight:600;
             text-transform:uppercase; letter-spacing:.04em; }
    .badge.sys  { background:var(--sys); color:#fff; }
    .badge.usr  { background:var(--usr); color:#fff; }
    .badge.asst { background:var(--asst); color:#fff; }
    .msg-idx { color:var(--muted); font-size:12px; }
    .text-block { white-space:pre-wrap; font-size:13.5px; margin:6px 0; }
    .conv-img { max-width:380px; max-height:380px; border-radius:4px;
                margin:8px 8px 8px 0; vertical-align:top; border:1px solid #2a2f3a; }
    .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
            gap:14px; }
    .tile { margin:0; background:var(--panel2); border-radius:6px; overflow:hidden;
            border:1px solid #2a2f3a; }
    .tile img { display:block; width:100%; height:auto; }
    .tile figcaption { padding:8px 10px; font-size:12px; color:var(--muted); }
    .tile code { font-size:11px; color:var(--acc); }
    """

    sys_msg = next((m for m in conv["messages"] if m["role"] == "system"), None)
    non_sys = [m for m in conv["messages"] if m["role"] != "system"]
    msgs_html = []
    if sys_msg is not None:
        msgs_html.append(render_message(0, sys_msg))
    for i, m in enumerate(non_sys, start=1):
        msgs_html.append(render_message(i, m))

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CR trajectory example — env0</title>
<style>{css}</style>
</head><body>

<header>
  <h1>Camera Relocalization — single trajectory example</h1>
  <div class="sub">
    <code>SpatialGym-CameraRelocalization-v0</code> · agent
    <code>{html.escape(metadata['agent_cfg']['model'])}</code> · d={metadata['task_settings']['difficulty']} ·
    env_id 0
  </div>
  <nav>
    <a href="#overview">overview</a>
    <a href="#readme">README</a>
    <a href="#metadata">metadata</a>
    <a href="#trajectory">trajectory</a>
    <a href="#metrics">per-env metrics</a>
    <a href="#conversation">conversation</a>
    <a href="#images">all images</a>
  </nav>
</header>

<main>

<section id="overview">
  <h2>Overview</h2>
  <p class="summary-line">
    Goal: pos <code>{goal['goal_pos']}</code>, yaw_idx <code>{goal['goal_yaw_idx']}</code>,
    BFS optimal distance <code>{goal['bfs_distance']}</code>.
  </p>
  <p class="summary-line">
    Actions ({per_env['num_actions']}): <code>{html.escape(actions)}</code>
  </p>
  <p class="summary-line">
    Outcome: <span class="ok">success ✓</span> ·
    fov_iou <code>{per_env['fov_iou']}</code> · submitted_done
    <code>{per_env['submitted_done']}</code> · cost <code>{per_env['total_cost']}</code>
    (optimal {per_env['bfs_distance']}).
  </p>
</section>

<section id="readme">
  <h2>README.md</h2>
  <pre class="readme">{html.escape(readme)}</pre>
</section>

<section id="metadata">
  <h2>metadata.json</h2>
  {code(metadata)}
</section>

<section id="trajectory">
  <h2>trajectory.jsonl — turn-by-turn</h2>
  {render_traj_table(traj)}
</section>

<section id="metrics">
  <h2>per_env_metrics.json</h2>
  {code(per_env)}
  <h2 style="margin-top:18px;">run_summary.json (whole 2-env run, for reference)</h2>
  {code(run_summary)}
</section>

<section id="conversation">
  <h2>conversation.jsonl — full agent ↔ env dialogue</h2>
  <p class="summary-line">
    {len(conv['messages'])} messages total ({sum(1 for m in conv['messages'] if m['role']=='user')} user ·
    {sum(1 for m in conv['messages'] if m['role']=='assistant')} assistant · 1 system).
    Images embedded inline by <code>path</code>.
  </p>
  {''.join(msgs_html)}
</section>

<section id="images">
  <h2>All images (env0)</h2>
  <p class="summary-line">Naming: <code>env{{N}}_t{{turn}}_{{slot}}.png</code>. <code>slot</code> = the image's position in the message content list; at turn 0 slot 1 is the GOAL image and slot 3 is the CURRENT (initial) image, from turn 1+ slot 1 is the CURRENT image.</p>
  {render_image_grid()}
</section>

</main>
</body></html>
"""
    (HERE / "index.html").write_text(page)
    print(f"wrote {HERE / 'index.html'}  ({(HERE / 'index.html').stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
