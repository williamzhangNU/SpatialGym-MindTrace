#!/usr/bin/env python3
"""
Visualize GPT vs Gemini VLM scores: scatter plots (per dimension) and radar charts
for two scenes with the largest quality gap. Outputs to visualization/output/.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Same dimension order as vlm_score_internscenes_gen
DIMENSIONS = [
    "structural_complexity",
    "structural_plausibility",
    "visual_clarity",
    "object_density",
    "object_plausibility",
    "traversable_space",
]
DIM_LABELS = [
    "Structural\ncomplexity",
    "Structural\nplausibility",
    "Visual\nclarity",
    "Object\ndensity",
    "Object\nplausibility",
    "Traversable\nspace",
]

SCRIPT_DIR = Path(__file__).resolve().parent
VLM_SCORES_ROOT = SCRIPT_DIR.parent / "vlm_scores"
OUTPUT_DIR = SCRIPT_DIR / "output"


def load_scores(provider: str) -> Dict[str, Dict[str, int]]:
    """Load all score JSONs for a provider. Returns scene_id -> {dim: score}."""
    root = VLM_SCORES_ROOT / provider
    if not root.exists():
        return {}
    out: Dict[str, Dict[str, int]] = {}
    for room_dir in root.iterdir():
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        for f in room_dir.glob("*.json"):
            scene_id = f"{room_type}/{f.stem}"
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                scores = {}
                for d in DIMENSIONS:
                    if d in data.get("scores", {}):
                        scores[d] = int(data["scores"][d]["score"])
                if len(scores) == len(DIMENSIONS):
                    out[scene_id] = scores
            except Exception:
                continue
    return out


def collect_paired(
    openai_scores: Dict[str, Dict[str, int]],
    gemini_scores: Dict[str, Dict[str, int]],
) -> List[Tuple[str, Dict[str, int], Dict[str, int]]]:
    """Return list of (scene_id, gpt_scores, gemini_scores) for scenes with both."""
    paired = []
    for scene_id in openai_scores:
        if scene_id not in gemini_scores:
            continue
        paired.append((scene_id, openai_scores[scene_id], gemini_scores[scene_id]))
    return paired


def plot_scatter_per_dimension(
    paired: List[Tuple[str, Dict[str, int], Dict[str, int]]],
    n_openai_only: int,
    out_dir: Path,
) -> None:
    """One figure with 2x3 subplots (6 dimensions). Purple scheme, thin outline, low fill alpha."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass
    n = len(paired)
    s_base = 55
    # Purple: square markers (no circles), fill + darker thicker outline
    point_color = "#8E24AA"
    edge_color = "#311B92"
    diag_color = "#9E9E9E"
    # Each subplot flatter (wider than tall): 2 rows x 3 cols → width/3 > height/2
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, (ax, dim) in enumerate(zip(axes.flat, DIMENSIONS)):
        pairs = [(p[1][dim], p[2][dim]) for p in paired]
        counts = Counter(pairs)
        xy = list(counts.keys())
        cnt = list(counts.values())
        xs = [x for x, y in xy]
        ys = [y for x, y in xy]
        sizes = [s_base * c * c for c in cnt]
        lims = (0.5, 10.5)
        # Band |GPT − Gemini| ≤ 1: fill between y = x−1 and y = x+1 (low alpha)
        x_fill = np.linspace(lims[0], lims[1], 200)
        y_low = np.maximum(lims[0], x_fill - 1)
        y_high = np.minimum(lims[1], x_fill + 1)
        ax.fill_between(x_fill, y_low, y_high, color="#B39DDB", alpha=0.18, zorder=0)
        # Lines y = x±1 (clip to axes): y=x-1 from (1.5,0.5) to (10.5,9.5); y=x+1 from (0.5,1.5) to (9.5,10.5)
        ax.plot([1.5, 10.5], [0.5, 9.5], color="#9E9E9E", ls=":", lw=0.9, zorder=1)
        ax.plot([0.5, 9.5], [1.5, 10.5], color="#9E9E9E", ls=":", lw=0.9, zorder=1)
        ax.plot(lims, lims, color=diag_color, ls="--", lw=1.0, label="y = x", zorder=1)
        ax.scatter(
            xs, ys, s=sizes, alpha=0.42, c=point_color, marker="*",
            edgecolors=edge_color, linewidths=0.9, zorder=2,
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        # No equal aspect: each subplot fills its cell → visually flatter (not square)
        ax.set_xlabel("GPT score", fontsize=10)
        ax.set_ylabel("Gemini score", fontsize=10)
        ax.set_title(dim.replace("_", " ").title(), fontsize=11)
        ax.set_xticks(range(1, 11))
        ax.set_yticks(range(1, 11))
        if i == 0:
            sub = f"n = {n} (both models)"
            if n_openai_only > 0:
                sub += f"  ·  {n_openai_only} OpenAI-only excluded"
            ax.text(0.02, 0.98, sub, transform=ax.transAxes, fontsize=7, va="top", ha="left", color=".5")
        if i == 0:
            ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "scatter_all_dimensions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved 1 combined scatter figure (6 dims) to {out_dir}")


def mean_score(s: Dict[str, int]) -> float:
    return np.mean([s[d] for d in DIMENSIONS])


def plot_radar_two_scenes(
    paired: List[Tuple[str, Dict[str, int], Dict[str, int]]],
    out_dir: Path,
) -> None:
    """Low = lowest mean in bathroom; High = global highest. Two separate radars: low=blue/green, high=pink/purple."""
    if len(paired) < 2:
        print("[plot] Not enough paired scenes for radar; need at least 2.")
        return
    scene_means = [(sid, (mean_score(g) + mean_score(gg)) / 2) for sid, g, gg in paired]
    bathroom_means = [(sid, m) for sid, m in scene_means if sid.startswith("bathroom/")]
    if bathroom_means:
        bathroom_means.sort(key=lambda x: x[1])
        low_id = bathroom_means[0][0]
    else:
        scene_means.sort(key=lambda x: x[1])
        low_id = scene_means[0][0]
    scene_means.sort(key=lambda x: x[1])
    high_id = scene_means[-1][0]
    low_data = next((p for p in paired if p[0] == low_id), None)
    high_data = next((p for p in paired if p[0] == high_id), None)
    if not low_data or not high_data:
        return
    n = len(DIMENSIONS)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    lw = 1.0

    # Two figures: low = blue/green (GPT/Gemini), high = pink/purple (GPT/Gemini); thin lines, low-alpha fill
    palettes = [
        (low_id, low_data[1], low_data[2], "low", "radar_low_quality", "#1A5276", "#1E8449"),
        (high_id, high_data[1], high_data[2], "high", "radar_high_quality", "#D81B60", "#7B1FA2"),
    ]
    for scene_id, gpt_s, gemini_s, palette_name, fname, gpt_color, gemini_color in palettes:
        gpt_vals = [gpt_s[d] for d in DIMENSIONS] + [gpt_s[DIMENSIONS[0]]]
        gemini_vals = [gemini_s[d] for d in DIMENSIONS] + [gemini_s[DIMENSIONS[0]]]
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection="polar"))
        ax.plot(angles, gpt_vals, color=gpt_color, lw=lw, solid_capstyle="round", label="GPT", zorder=2)
        ax.fill(angles, gpt_vals, color=gpt_color, alpha=0.2, zorder=1)
        ax.plot(angles, gemini_vals, color=gemini_color, lw=lw, solid_capstyle="round", label="Gemini", zorder=2)
        ax.fill(angles, gemini_vals, color=gemini_color, alpha=0.2, zorder=1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(DIM_LABELS, size=9)
        ax.set_ylim(0, 10)
        ax.set_yticks([2, 4, 6, 8, 10])
        ax.set_title(f"{palette_name.capitalize()} quality: {scene_id}", fontsize=12)
        ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.0), framealpha=0.92, fontsize=9)
        fig.tight_layout()
        safe_id = scene_id.replace("/", "_")
        fig.savefig(out_dir / f"{fname}_{safe_id}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"[plot] Saved 2 radar figures (low=blue/green, high=pink/purple) to {out_dir}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    openai_scores = load_scores("openai")
    gemini_scores = load_scores("gemini")
    paired = collect_paired(openai_scores, gemini_scores)
    openai_only = sorted(set(openai_scores) - set(gemini_scores))
    n_openai_only = len(openai_only)
    print(f"[plot] OpenAI: {len(openai_scores)} scenes  |  Gemini: {len(gemini_scores)} scenes  |  Paired (both): {len(paired)}")
    if n_openai_only > 0:
        print(f"[plot] Scatter uses only paired scenes. Missing Gemini for: {openai_only}")
    if not paired:
        print("[plot] No paired scenes; nothing to plot.")
        return
    plot_scatter_per_dimension(paired, n_openai_only, OUTPUT_DIR)
    plot_radar_two_scenes(paired, OUTPUT_DIR)
    print(f"[plot] All figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
