#!/usr/bin/env python3
"""
Apply category_sampling_rules.json to outputs/object_type_inventory.json.

- Refreshes category_buckets in category_sampling_rules.json for every type seen in inventory.
- Writes per-scene sampleable stats to outputs/sampleable_per_scene.json (includes sampleable_by_room_type).
- Plots histograms with coarse bins (min–max, few bins; suited to few scenes).
- Parses each scene USDA: under Root/Meshes, scopes named <roomtype>_<digits> group Xforms; violin
  of total sampleable instances per scene for the most common room types.

Pure Python + matplotlib; no Isaac.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np

Bucket = Literal["static", "movable_small", "movable_large"]

THIS_DIR = Path(__file__).resolve().parent
RULES_PATH = THIS_DIR / "category_sampling_rules.json"
INVENTORY_PATH = THIS_DIR / "outputs" / "object_type_inventory.json"
OUT_STATS = THIS_DIR / "outputs" / "sampleable_per_scene.json"
OUT_VIZ_DIR = THIS_DIR / "outputs" / "visualization"

# USDA: room scopes under Meshes look like bedroom_767840, kitchen_914234340.
_SCOPE_DEF_RE = re.compile(r'^\s*def Scope "([^"]+)"\s*(\(|{|$)')
_XFORM_DEF_RE = re.compile(r'^\s*def Xform "([^"]+)"\s*(\(|{|$)')
_PRIM_TO_TYPE_RE = re.compile(r"^(.+)_(\d+)$")
_NUMBERED_ROOM_SCOPE_RE = re.compile(r"^(.+)_(\d+)$")

# How many room-type columns to show in the violin chart (by room-instance count across dataset).
TOP_ROOM_TYPES_FOR_VIOLIN = 6

COLOR_BLUE = "#9BB8E8"
EDGE_BLUE = "#6B95D4"
COLOR_PINK = "#E8B4BC"
EDGE_PINK = "#C98A94"
COLOR_GREEN = "#A5D6A7"
EDGE_GREEN = "#66BB6A"
MEAN_LINE_COLOR = "#424242"


def _apply_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass


def _annotate_histogram_bars(
    ax,
    counts: np.ndarray,
    patches: list,
    *,
    fontsize: int = 8,
) -> None:
    ymax = float(np.max(counts)) if len(counts) else 0.0
    for rect, h in zip(patches, counts):
        h = float(h)
        if h <= 0:
            continue
        x = rect.get_x() + rect.get_width() / 2.0
        ax.text(
            x,
            h,
            str(int(h)),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#212121",
        )
    if ymax > 0:
        ax.set_ylim(0, ymax * 1.2)


def _histogram_bin_edges(
    values: list[int],
    *,
    max_bins: int = 10,
    min_bins: int = 4,
) -> np.ndarray:
    """Equal-width bins from min to max (coarse; not one bin per integer)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.array([-0.5, 0.5])
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if lo == hi:
        pad = 0.5 if lo == 0 else abs(lo) * 0.05
        return np.array([lo - pad, hi + pad])
    n_bins = min(max_bins, max(min_bins, 8))
    return np.linspace(lo, hi, n_bins + 1)


def _find_scene_usda(scene_dir: Path) -> Path | None:
    if not scene_dir.is_dir():
        return None
    preferred = scene_dir / f"{scene_dir.name}.usda"
    if preferred.is_file():
        return preferred
    usdas = sorted(scene_dir.glob("*.usda"))
    return usdas[0] if usdas else None


def _parse_usda_sampleable_by_room_type(
    usda_path: Path,
    bucket_fn: Callable[[str], Bucket],
) -> dict[str, int]:
    """
    For one scene USDA: under Scope Meshes, each child Scope named <type>_<digits> is a room instance.
    Sum sampleable instance counts (non-static buckets) per room *type* (e.g. bedroom_1 + bedroom_2 -> bedroom).
    """
    text = usda_path.read_text(encoding="utf-8", errors="replace")
    totals: dict[str, int] = defaultdict(int)
    room_stack: list[tuple[int, str]] = []
    meshes_indent: int | None = None

    for raw in text.splitlines():
        line = raw.rstrip()
        st = line.strip()
        if not st or st.startswith("#"):
            continue
        # Brace-only lines share the same indent as their parent `def Scope`; treating them like
        # structural lines would pop the room stack before any child Xform is seen.
        if st in ("{", "}"):
            continue

        indent = len(line) - len(line.lstrip())
        while room_stack and indent <= room_stack[-1][0]:
            room_stack.pop()

        sm = _SCOPE_DEF_RE.match(line)
        if sm:
            name = sm.group(1)
            if name == "Meshes":
                meshes_indent = indent
            elif meshes_indent is not None and indent > meshes_indent:
                rm = _NUMBERED_ROOM_SCOPE_RE.match(name)
                if rm:
                    rt = rm.group(1).strip().lower()
                    room_stack.append((indent, rt))
            continue

        xm = _XFORM_DEF_RE.match(line)
        if not xm or not room_stack:
            continue
        prim = xm.group(1)
        pm = _PRIM_TO_TYPE_RE.match(prim)
        if not pm:
            continue
        ot = pm.group(1).strip().lower()
        if bucket_fn(ot) == "static":
            continue
        rt = room_stack[-1][1]
        totals[rt] += 1

    return dict(totals)


def _savefig_and_verify(path: Path, fig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    try:
        n = path.stat().st_size
    except OSError:
        n = 0
    if n < 800:
        print(f"[warn] {path} is only {n} bytes; check MPLBACKEND / DISPLAY.")


def load_taxonomy(path: Path) -> tuple[set[str], set[str], set[str], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tax = data.get("taxonomy") or {}
    static = {str(x).strip().lower() for x in tax.get("static_explicit", []) if str(x).strip()}
    small = {str(x).strip().lower() for x in tax.get("movable_small", []) if str(x).strip()}
    large = {str(x).strip().lower() for x in tax.get("movable_large", []) if str(x).strip()}
    rules = tax.get("rules") or {}
    return static, small, large, rules


def classify_object_type(
    raw_name: str,
    static_explicit: set[str],
    movable_small: set[str],
    movable_large: set[str],
    rules: dict[str, Any],
) -> Bucket:
    name = str(raw_name).strip().lower()
    if not name:
        return "static"
    if rules.get("category_contains_factory_substring_is_static", False) and "factory" in name:
        return "static"
    if name in static_explicit:
        return "static"
    if name in movable_small:
        return "movable_small"
    if name in movable_large:
        return "movable_large"
    default = str(rules.get("default_unlisted", "static")).strip().lower()
    if default in ("movable_small", "movable_large"):
        return default  # type: ignore[return-value]
    return "static"


def all_inventory_types(inv: dict[str, Any]) -> Iterable[str]:
    for e in inv.get("types", []) or []:
        if isinstance(e, dict) and e.get("name"):
            yield str(e["name"])
    per = inv.get("per_scene") or {}
    if isinstance(per, dict):
        for _sid, types in per.items():
            if isinstance(types, dict):
                for k in types:
                    yield str(k)


def refresh_rules_file(
    rules_path: Path,
    bucket_map: dict[str, str],
) -> None:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    data["category_buckets"] = dict(sorted(bucket_map.items(), key=lambda kv: kv[0].lower()))
    rules_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(f"Missing inventory: {INVENTORY_PATH}")
    if not RULES_PATH.is_file():
        raise FileNotFoundError(f"Missing rules: {RULES_PATH}")

    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    static_e, mov_s, mov_l, rules = load_taxonomy(RULES_PATH)

    names = sorted({str(c).strip() for c in all_inventory_types(inv) if str(c).strip()})
    bucket_map: dict[str, str] = {}
    for raw in names:
        key = str(raw).strip()
        b = classify_object_type(key, static_e, mov_s, mov_l, rules)
        bucket_map[key] = b

    refresh_rules_file(RULES_PATH, bucket_map)

    per_scene_in = inv.get("per_scene") or {}
    if not isinstance(per_scene_in, dict):
        raise ValueError("inventory per_scene must be a dict")

    src = inv.get("source_root")
    data_root = Path(str(src)).expanduser().resolve() if src else None
    if data_root is not None and not data_root.is_dir():
        print(f"[warn] source_root is not a directory ({data_root}); skipping room-type USDA parse.")
        data_root = None

    def _bucket(ot: str) -> Bucket:
        return classify_object_type(ot, static_e, mov_s, mov_l, rules)

    per_scene_out: dict[str, Any] = {}
    n_distinct_list: list[int] = []
    n_total_list: list[int] = []
    n_small_list: list[int] = []
    n_large_list: list[int] = []

    for scene_id in sorted(per_scene_in.keys()):
        cats = per_scene_in[scene_id]
        if not isinstance(cats, dict):
            continue
        sampleable_counts: dict[str, int] = {}
        small_instances = 0
        large_instances = 0
        for cat_raw, count in cats.items():
            cat = str(cat_raw).strip()
            if not cat:
                continue
            b = classify_object_type(cat, static_e, mov_s, mov_l, rules)
            if b == "static":
                continue
            n = int(count)
            if b == "movable_small":
                small_instances += n
            elif b == "movable_large":
                large_instances += n
            sampleable_counts[cat] = sampleable_counts.get(cat, 0) + n

        distinct = sorted(sampleable_counts.keys())
        total = sum(sampleable_counts.values())
        n_distinct_list.append(len(distinct))
        n_total_list.append(total)
        n_small_list.append(small_instances)
        n_large_list.append(large_instances)

        by_room: dict[str, int] = {}
        if data_root is not None:
            usda = _find_scene_usda(data_root / scene_id)
            if usda is not None and usda.is_file():
                try:
                    by_room = _parse_usda_sampleable_by_room_type(usda, _bucket)
                except OSError as exc:
                    print(f"[warn] room parse {scene_id}: {exc}")

        per_scene_out[scene_id] = {
            "sampleable_categories": distinct,
            "n_distinct_sampleable_categories": len(distinct),
            "sampleable_instance_total": total,
            "sampleable_movable_small_instances": small_instances,
            "sampleable_movable_large_instances": large_instances,
            "sampleable_counts_by_category": dict(sorted(sampleable_counts.items(), key=lambda kv: kv[0].lower())),
            "sampleable_by_room_type": dict(sorted(by_room.items(), key=lambda kv: kv[0].lower())),
        }

    n_scenes = len(per_scene_out)
    scene_order = sorted(per_scene_out.keys())
    room_mass: dict[str, float] = defaultdict(float)
    for sid in scene_order:
        br = per_scene_out[sid].get("sampleable_by_room_type") or {}
        if isinstance(br, dict):
            for rt, c in br.items():
                room_mass[str(rt)] += int(c)
    top_room_types = sorted(room_mass.keys(), key=lambda k: (-room_mass[k], k))[:TOP_ROOM_TYPES_FOR_VIOLIN]

    payload = {
        "rules_path": str(RULES_PATH),
        "inventory_path": str(INVENTORY_PATH),
        "source_root": str(data_root) if data_root is not None else None,
        "n_scenes": n_scenes,
        "per_scene": per_scene_out,
        "room_type_violin": {
            "top_room_types": top_room_types,
            "ranking_metric": "total_sampleable_instances_summed_across_scenes",
            "totals_by_room_type": {k: int(room_mass[k]) for k in top_room_types},
            "per_scene_values": {
                rt: {sid: int(per_scene_out[sid]["sampleable_by_room_type"].get(rt, 0)) for sid in scene_order}
                for rt in top_room_types
            },
        },
        "summary": {
            "distinct_sampleable_categories_per_scene": {
                "min": min(n_distinct_list) if n_distinct_list else 0,
                "max": max(n_distinct_list) if n_distinct_list else 0,
                "mean": float(np.mean(n_distinct_list)) if n_distinct_list else 0.0,
                "median": float(np.median(n_distinct_list)) if n_distinct_list else 0.0,
            },
            "sampleable_instances_per_scene": {
                "min": min(n_total_list) if n_total_list else 0,
                "max": max(n_total_list) if n_total_list else 0,
                "mean": float(np.mean(n_total_list)) if n_total_list else 0.0,
                "median": float(np.median(n_total_list)) if n_total_list else 0.0,
            },
            "movable_small_instances_per_scene": {
                "min": min(n_small_list) if n_small_list else 0,
                "max": max(n_small_list) if n_small_list else 0,
                "mean": float(np.mean(n_small_list)) if n_small_list else 0.0,
                "median": float(np.median(n_small_list)) if n_small_list else 0.0,
            },
            "movable_large_instances_per_scene": {
                "min": min(n_large_list) if n_large_list else 0,
                "max": max(n_large_list) if n_large_list else 0,
                "mean": float(np.mean(n_large_list)) if n_large_list else 0.0,
                "median": float(np.median(n_large_list)) if n_large_list else 0.0,
            },
        },
    }
    OUT_STATS.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATS.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    OUT_VIZ_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()

    title_suffix = f"InteriorAgent, n = {n_scenes}"

    bins_distinct = _histogram_bin_edges(n_distinct_list, max_bins=10, min_bins=4)

    fig1, ax1 = plt.subplots(figsize=(10, 4.5))
    n1, _b1, patches1 = ax1.hist(
        n_distinct_list,
        bins=bins_distinct,
        color=COLOR_BLUE,
        alpha=0.85,
        edgecolor=EDGE_BLUE,
        linewidth=0.8,
    )
    mean1 = float(np.mean(n_distinct_list)) if n_distinct_list else 0.0
    ax1.axvline(
        mean1,
        color=MEAN_LINE_COLOR,
        linestyle="--",
        linewidth=1.4,
        zorder=5,
        label=f"Mean = {mean1:.2f}",
    )
    _annotate_histogram_bars(ax1, n1, patches1, fontsize=9)
    ax1.tick_params(axis="y", labelsize=9)
    ax1.locator_params(axis="x", nbins=10)
    ax1.set_xlabel("Distinct sampleable categories per scene", fontsize=10)
    ax1.set_ylabel("Number of scenes", fontsize=10)
    ax1.set_title(
        f"Distribution of sampleable category diversity ({title_suffix})",
        fontsize=11,
    )
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.92)
    fig1.tight_layout()
    p1 = OUT_VIZ_DIR / "histogram_distinct_sampleable_categories.png"
    _savefig_and_verify(p1, fig1)

    fig2, ax2 = plt.subplots(figsize=(11, 4.5))
    if n_total_list:
        bins_total = _histogram_bin_edges(n_total_list, max_bins=10, min_bins=4)
        n2, _b2, patches2 = ax2.hist(
            n_total_list,
            bins=bins_total,
            color=COLOR_PINK,
            alpha=0.85,
            edgecolor=EDGE_PINK,
            linewidth=0.8,
        )
        mean2 = float(np.mean(n_total_list))
        ax2.axvline(
            mean2,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {mean2:.2f}",
        )
        _annotate_histogram_bars(ax2, n2, patches2, fontsize=8)
        ax2.tick_params(axis="y", labelsize=9)
        ax2.locator_params(axis="x", nbins=10)
        ax2.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax2.set_xlabel("Total sampleable object instances per scene", fontsize=10)
    ax2.set_ylabel("Number of scenes", fontsize=10)
    ax2.set_title(
        f"Distribution of sampleable instance counts ({title_suffix})",
        fontsize=11,
    )
    fig2.tight_layout()
    p2 = OUT_VIZ_DIR / "histogram_sampleable_instance_totals.png"
    _savefig_and_verify(p2, fig2)

    fig3, ax3 = plt.subplots(figsize=(11, 4.5))
    if n_small_list:
        bins_small = _histogram_bin_edges(n_small_list, max_bins=10, min_bins=4)
        n3, _b3, patches3 = ax3.hist(
            n_small_list,
            bins=bins_small,
            color=COLOR_BLUE,
            alpha=0.85,
            edgecolor=EDGE_BLUE,
            linewidth=0.8,
        )
        mean3 = float(np.mean(n_small_list))
        ax3.axvline(
            mean3,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {mean3:.2f}",
        )
        _annotate_histogram_bars(ax3, n3, patches3, fontsize=8)
        ax3.tick_params(axis="y", labelsize=9)
        ax3.locator_params(axis="x", nbins=10)
        ax3.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax3.set_xlabel("Movable-small instance count per scene", fontsize=10)
    ax3.set_ylabel("Number of scenes", fontsize=10)
    ax3.set_title(
        f"Movable-small sampleable instances ({title_suffix})",
        fontsize=11,
    )
    fig3.tight_layout()
    p3 = OUT_VIZ_DIR / "histogram_sampleable_movable_small_instances.png"
    _savefig_and_verify(p3, fig3)

    fig4, ax4 = plt.subplots(figsize=(10, 4.5))
    if n_large_list:
        bins_large = _histogram_bin_edges(n_large_list, max_bins=10, min_bins=4)
        n4, _b4, patches4 = ax4.hist(
            n_large_list,
            bins=bins_large,
            color=COLOR_GREEN,
            alpha=0.85,
            edgecolor=EDGE_GREEN,
            linewidth=0.8,
        )
        mean4 = float(np.mean(n_large_list))
        ax4.axvline(
            mean4,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {mean4:.2f}",
        )
        _annotate_histogram_bars(ax4, n4, patches4, fontsize=9)
        ax4.tick_params(axis="y", labelsize=9)
        ax4.locator_params(axis="x", nbins=10)
        ax4.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax4.set_xlabel("Movable-large instance count per scene", fontsize=10)
    ax4.set_ylabel("Number of scenes", fontsize=10)
    ax4.set_title(
        f"Movable-large sampleable instances ({title_suffix})",
        fontsize=11,
    )
    fig4.tight_layout()
    p4 = OUT_VIZ_DIR / "histogram_sampleable_movable_large_instances.png"
    _savefig_and_verify(p4, fig4)

    p6: Path | None = None
    if top_room_types:
        violin_rows = [
            [int(per_scene_out[sid]["sampleable_by_room_type"].get(rt, 0)) for sid in scene_order]
            for rt in top_room_types
        ]
        fig6, ax6 = plt.subplots(figsize=(11, 5))
        pos = np.arange(1, len(top_room_types) + 1)
        parts = ax6.violinplot(
            [np.asarray(row, dtype=float) for row in violin_rows],
            positions=pos,
            showmeans=True,
            showmedians=True,
            widths=0.72,
        )
        for body in parts.get("bodies", []) or []:
            body.set_facecolor(COLOR_PINK)
            body.set_edgecolor(EDGE_PINK)
            body.set_alpha(0.88)

        # Min / max of the per-scene values, labeled to the right of each violin.
        text_x_shift = 0.42
        for xi, row in zip(pos, violin_rows):
            arr = np.asarray(row, dtype=float)
            vmin_f = float(np.min(arr))
            vmax_f = float(np.max(arr))
            x_txt = float(xi) + text_x_shift
            if vmin_f == vmax_f:
                ax6.text(
                    x_txt,
                    vmin_f,
                    f"min=max {int(vmin_f)}",
                    fontsize=8,
                    va="center",
                    ha="left",
                    color=MEAN_LINE_COLOR,
                )
            else:
                ax6.text(
                    x_txt,
                    vmin_f,
                    f"min {int(vmin_f)}",
                    fontsize=8,
                    va="center",
                    ha="left",
                    color=MEAN_LINE_COLOR,
                )
                ax6.text(
                    x_txt,
                    vmax_f,
                    f"max {int(vmax_f)}",
                    fontsize=8,
                    va="center",
                    ha="left",
                    color=MEAN_LINE_COLOR,
                )

        ax6.set_xticks(pos)
        ax6.set_xticklabels(top_room_types, fontsize=9, rotation=28, ha="right")
        ax6.set_ylabel("Sampleable instances in scene (sum over all rooms of this type)", fontsize=10)
        ax6.set_xlabel("Room type (from USDA Meshes/<type>_<id> scopes)", fontsize=10)
        ax6.set_title(
            f"Per-scene sampleable counts by room type ({title_suffix}; top {len(top_room_types)} by total sampleable mass)",
            fontsize=11,
        )
        ax6.tick_params(axis="y", labelsize=9)
        y0, y1 = ax6.get_ylim()
        y_pad = (y1 - y0) * 0.1 if y1 > y0 else 1.0
        ax6.set_ylim(y0 - y_pad, y1 + y_pad)
        x0, x1 = ax6.get_xlim()
        ax6.set_xlim(x0, x1 + 0.55)
        fig6.tight_layout()
        p6 = OUT_VIZ_DIR / "violin_sampleable_by_room_type.png"
        _savefig_and_verify(p6, fig6)

    print(f"Updated category buckets in {RULES_PATH}")
    print(f"Wrote {OUT_STATS}")
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")
    print(f"Wrote {p3}")
    print(f"Wrote {p4}")
    if p6 is not None:
        print(f"Wrote {p6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
