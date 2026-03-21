"""Analyze saved SpatialGym runs — no Isaac Lab dependency.

Usage::

    python scripts/analyze.py summarize <run_dir>
    python scripts/analyze.py report <run_dir> [-o output.md]
    python scripts/analyze.py compare <run_dir_1> <run_dir_2> ...
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, stdev


@dataclass
class RunData:
    """All data loaded from a single saved run directory."""

    metadata: dict
    trajectories: list[dict]
    conversations: list[dict]
    metrics: dict
    run_dir: Path


def load_run(run_dir: str | Path) -> RunData:
    """Load a saved run directory into a ``RunData`` object.

    Args:
        run_dir: Path to a run directory (must contain metadata.json,
            trajectories.jsonl, conversations.jsonl, summary.json).

    Returns:
        Populated ``RunData``.

    Example::

        data = load_run("logs/SpatialGym-MentalRotation-v0/random/run_20260319_150000")
        print(data.metadata["model"])   # "random"
        print(len(data.trajectories))   # number of envs
    """
    rd = Path(run_dir)
    return RunData(
        metadata=_read_json(rd / "metadata.json"),
        trajectories=_read_jsonl(rd / "trajectories.jsonl"),
        conversations=_read_jsonl(rd / "conversations.jsonl"),
        metrics=_read_json(rd / "summary.json"),
        run_dir=rd,
    )


def summarize_run(data: RunData) -> dict:
    """Compute per-run summary statistics and print a formatted table.

    Args:
        data: Loaded ``RunData``.

    Returns:
        Dict with keys: num_envs, success_rate, avg_turns, median_turns,
        total_reward, avg_reward.

    Example::

        data = load_run("logs/.../run_20260319_150000")
        stats = summarize_run(data)
        print(stats["success_rate"])  # 0.75
    """
    trajs = data.trajectories
    num_envs = len(trajs)
    if num_envs == 0:
        return {"num_envs": 0, "success_rate": 0.0}

    successes = 0
    turn_counts: list[int] = []
    rewards: list[float] = []
    for traj in trajs:
        # Each traj is a JSONL record — turns are the list of step dicts
        turns = traj if isinstance(traj, list) else traj.get("turns", [])
        total_reward = sum(t.get("reward", 0.0) for t in turns)
        rewards.append(total_reward)
        turn_counts.append(len(turns))
        if turns and turns[-1].get("terminated", False) and total_reward > 0:
            successes += 1

    summary = {
        "num_envs": num_envs,
        "success_rate": successes / num_envs,
        "avg_turns": mean(turn_counts) if turn_counts else 0,
        "median_turns": median(turn_counts) if turn_counts else 0,
        "total_reward": sum(rewards),
        "avg_reward": mean(rewards) if rewards else 0,
    }

    print(f"{'Metric':<20} {'Value':>10}")
    print("-" * 32)
    for k, v in summary.items():
        print(f"{k:<20} {v:>10.4f}" if isinstance(v, float) else f"{k:<20} {v:>10}")

    return summary


def aggregate_runs(log_dir: str, task_name: str, agent_model: str) -> dict:
    """Aggregate metrics across all runs for the same task + model.

    Reads ``summary.json`` from each run directory under
    ``{log_dir}/{task_name}/{agent_model}/``.

    Args:
        log_dir: Root logging directory.
        task_name: Task identifier (e.g. ``"SpatialGym-MentalRotation-v0"``).
        agent_model: Agent model name (e.g. ``"random"``).

    Returns:
        Dict with num_runs and mean/std for each metric key.

    Example::

        stats = aggregate_runs("logs/", "SpatialGym-MentalRotation-v0", "gpt-5-mini")
        print(stats["avg_reward_mean"], stats["avg_reward_std"])
    """
    base = Path(log_dir) / task_name / agent_model
    if not base.exists():
        return {}

    summaries = []
    for run_dir in sorted(base.iterdir()):
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            summaries.append(_read_json(summary_path))

    if not summaries:
        return {}

    result: dict = {"num_runs": len(summaries)}
    for key in ("avg_reward", "success_rate"):
        values = [s.get(key, 0.0) for s in summaries]
        result[f"{key}_mean"] = mean(values)
        result[f"{key}_std"] = stdev(values) if len(values) > 1 else 0.0
    return result


def compare_runs(run_dirs: list[str | Path]) -> dict:
    """Side-by-side comparison of multiple runs (e.g. different models).

    Prints a formatted table and returns a dict mapping model name to metrics.

    Args:
        run_dirs: Paths to run directories to compare.

    Returns:
        ``{model_name: metrics_dict, ...}``

    Example::

        comparison = compare_runs([
            "logs/SpatialGym-MentalRotation-v0/random/run_20260319_150000",
            "logs/SpatialGym-MentalRotation-v0/gpt-5-mini/run_20260319_150500",
        ])
    """
    comparison: dict = {}
    for rd in run_dirs:
        data = load_run(rd)
        model = data.metadata.get("model", "unknown")
        comparison[model] = data.metrics

    models = list(comparison.keys())
    if not models:
        return comparison

    header = f"{'Metric':<25}" + "".join(f"{m:>15}" for m in models)
    print(header)
    print("-" * len(header))
    all_keys: set[str] = set()
    for m in comparison.values():
        all_keys.update(m.keys())
    for key in sorted(all_keys):
        row = f"{key:<25}"
        for m in models:
            val = comparison[m].get(key, "—")
            row += f"{val:>15.4f}" if isinstance(val, (int, float)) else f"{str(val):>15}"
        print(row)

    return comparison


def generate_report(data: RunData, output_path: str | None = None) -> Path:
    """Generate a Markdown report with metadata, metrics, and conversations.

    The report embeds images using relative paths (``![](images/...)``),
    so it renders correctly when opened from the run directory.

    Args:
        data: Loaded ``RunData``.
        output_path: Where to write. Defaults to ``{run_dir}/report.md``.

    Returns:
        Path to the generated report file.

    Example::

        data = load_run("logs/.../run_20260319_150000")
        report_path = generate_report(data)
        print(f"Report written to {report_path}")
        # Open report.md in VSCode or view on GitHub — images render inline.
    """
    out = Path(output_path) if output_path else data.run_dir / "report.md"
    meta = data.metadata
    lines = [
        f"# Run Report: {meta.get('task', 'unknown')}",
        "",
        f"**Model:** {meta.get('model', 'unknown')}  ",
        f"**Agent:** {meta.get('agent_class', 'unknown')}  ",
        f"**Mode:** {meta.get('mode', 'unknown')}  ",
        f"**Envs:** {meta.get('num_envs', '?')}  ",
        f"**Max turns:** {meta.get('max_turns', '?')}  ",
        f"**Wall time:** {meta.get('wall_time_s', '?')}s  ",
        f"**Started:** {meta.get('started_at', '?')}  ",
        "",
        "## Metrics",
        "",
    ]
    for k, v in data.metrics.items():
        lines.append(f"- **{k}:** {v:.4f}" if isinstance(v, float) else f"- **{k}:** {v}")
    lines.append("")

    lines.append("## Conversations")
    lines.append("")
    for conv in data.conversations:
        env_id = conv.get("env_id", "?")
        lines.append(f"### Env {env_id}")
        lines.append("")
        for msg in conv.get("messages", []):
            role = msg.get("role", "?")
            lines.append(f"**{role}:**")
            lines.append("")
            for content in msg.get("content", []):
                if content.get("type") == "image":
                    lines.append(f"![env{env_id}]({content.get('path', '')})")
                else:
                    lines.append(content.get("text", ""))
            lines.append("")
            lines.append("---")
            lines.append("")

    out.write_text("\n".join(lines))
    return out


# -- Private helpers --

def _read_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# -- CLI entry point --

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/analyze.py",
        description="Analyze saved SpatialGym runs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sum = sub.add_parser("summarize", help="Print summary statistics for a run.")
    p_sum.add_argument("run_dir", type=str, help="Path to the run directory.")

    p_rep = sub.add_parser("report", help="Generate a Markdown report for a run.")
    p_rep.add_argument("run_dir", type=str, help="Path to the run directory.")
    p_rep.add_argument("-o", "--output", type=str, default=None, help="Output path (default: <run_dir>/report.md).")

    p_cmp = sub.add_parser("compare", help="Compare metrics across multiple runs.")
    p_cmp.add_argument("run_dirs", nargs="+", type=str, help="Paths to run directories.")

    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    if args.command == "summarize":
        summarize_run(load_run(args.run_dir))
    elif args.command == "report":
        data = load_run(args.run_dir)
        path = generate_report(data, output_path=args.output)
        print(f"Report written to {path}")
    elif args.command == "compare":
        compare_runs(args.run_dirs)
