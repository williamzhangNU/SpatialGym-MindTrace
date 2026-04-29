"""Scene-time utilities for Camera Relocalization.

Everything that runs **once at env setup** (or once per variation at first
load): per-variation walkable / visibility data structures, JSON loaders,
and dataset-aware lighting. Runtime sampling + tensor kinematics live in
:mod:`navigation_utils`.

Public API:

- ``WalkableData`` / ``VisibilityData``: per-variation dataclasses.
  ``VisibilityData.weighted_iou`` is the core threshold-and-rescale FOV
  IoU computation (kept on the dataclass because it operates on its own
  fields).
- ``load_walkable_data`` / ``load_visibility``: low-level JSON loaders.
- ``load_variation`` / ``load_visibility_for_variation``: convenience
  wrappers that resolve manifest entry paths.
- ``configure_lighting``: dataset-aware lighting preset (interioragent /
  internscenes-gen / scenesmith).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import numpy as np
from isaaclab.assets import AssetBaseCfg

from spatial_gym.core.assets import AssetEntry
from spatial_gym.core.utils.rotation import euler_xyz_to_quat

from .constants import FOV_IOU_THRESHOLD

if TYPE_CHECKING:
    from .camera_relocalization_env_cfg import CameraRelocalizationEnvCfg


# -- Walkable grid -------------------------------------------------------------

@dataclass
class WalkableData:
    """Pre-computed navigation data for a single scene variation.

    Attributes:
        cells: Walkable grid cells as ``(ix, iy)`` integer indices.
        adjacency: Per-cell adjacency mask ``{(ix, iy): [east, north, west, south]}``
            where each bool indicates whether moving one cell in that
            direction stays inside the walkable region.
        pairs: Precomputed (init, goal) navigation pairs. Each entry has
            keys ``goal``, ``init`` (lists ``[ix, iy, yaw_idx]``),
            ``d`` (difficulty score), ``len`` (BFS length), ``turns``.
        step: Grid cell size in metres.
    """

    cells: set[tuple[int, int]]
    adjacency: dict[tuple[int, int], list[int]]
    pairs: list[dict]
    step: float


def load_walkable_data(walkable_path: Path, diff_path: Path) -> WalkableData:
    """Load walkable cells + difficulty pairs from preprocessed JSON files.

    Args:
        walkable_path: Path to ``walkable_cells.json`` (cells + adjacency + step).
        diff_path: Path to ``difficulty_scores.json`` (precomputed pairs).

    Returns:
        Populated ``WalkableData``.

    Raises:
        FileNotFoundError: Either file does not exist.
    """
    if not walkable_path.exists():
        raise FileNotFoundError(
            f"walkable_cells.json not found: {walkable_path}. "
            "Run assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh"
        )
    if not diff_path.exists():
        raise FileNotFoundError(
            f"difficulty_scores.json not found: {diff_path}. "
            "Run assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh"
        )

    with open(walkable_path) as f:
        wdata = json.load(f)
    with open(diff_path) as f:
        diff_data = json.load(f)

    cells = {(c[0], c[1]) for c in wdata["cells"]}
    adjacency = {
        (int(k.split(",")[0]), int(k.split(",")[1])): v
        for k, v in wdata.get("adjacency", {}).items()
    }
    pairs = [
        {
            "goal": [p["goal"][0], p["goal"][1], p["goal"][2]],
            "init": [p["init"][0], p["init"][1], p["init"][2]],
            "d": p["d"],
            "len": p["len"],
            "turns": p.get("turns", 0),
        }
        for p in diff_data.get("pairs", [])
    ]
    return WalkableData(cells=cells, adjacency=adjacency, pairs=pairs, step=wdata["step"])


def load_variation(entry: AssetEntry, manifest_dir: Path) -> WalkableData:
    """Resolve manifest paths and load one variation's :class:`WalkableData`.

    Print line emitted here to keep the env class focused on hooks.

    Args:
        entry: Manifest entry with ``meta["walkable_cells"]`` and
            ``meta["difficulty_scores"]`` (paths absolute or relative to
            ``manifest_dir``).
        manifest_dir: Directory of the manifest file (used to resolve
            relative paths).

    Returns:
        Populated :class:`WalkableData`.
    """
    walkable_path = _resolve(entry.meta.get("walkable_cells", ""), manifest_dir)
    diff_path = _resolve(entry.meta.get("difficulty_scores", ""), manifest_dir)
    data = load_walkable_data(walkable_path, diff_path)
    print(
        f"[CameraRelocalization] {entry.id}: "
        f"{len(data.cells)} walkable, {len(data.pairs)} pairs (step={data.step}m)"
    )
    return data


def _resolve(raw: str, manifest_dir: Path) -> Path:
    """Resolve a manifest path string against the manifest directory."""
    p = Path(raw)
    return p if p.is_absolute() else (manifest_dir / p).resolve()


# -- Pairwise visibility (weighted-FOV-IOU metric) -----------------------------

@dataclass
class VisibilityData:
    """Pairwise weighted-FOV overlap between all reachable camera states.

    Attributes:
        state_to_idx: ``(ix, iy, yaw) → index`` lookup. Covers
            ``open_positions × 4 yaws`` from preprocessing.
        W_sums: Per-state total visible-cell weight, shape ``(N,)``.
        overlap: Sparse upper-triangle overlap map keyed by ``(i, j)`` with
            ``i < j``. Missing keys → overlap 0.
    """

    state_to_idx: dict[tuple[int, int, int], int]
    W_sums: np.ndarray
    overlap: dict[tuple[int, int], float]

    def weighted_iou(
        self,
        state_a: tuple[int, int, int],
        state_b: tuple[int, int, int],
    ) -> float:
        """Weighted-FOV IOU between two states, thresholded and rescaled.

        Raw IOU = ``Σ_c min(W_a[c], W_b[c]) / Σ_c max(W_a[c], W_b[c])``,
        computed from the stored overlap and ``W_sums`` via the identity
        ``max = a + b - min``. The raw value is then mapped through
        :data:`FOV_IOU_THRESHOLD`: values below the threshold collapse to
        ``0``, the rest is linearly rescaled to ``[0, 1]``.

        Returns ``1.0`` for identical states, ``0.0`` if either state has
        empty view or is missing from ``state_to_idx`` (defensive fallback —
        the forward-move invariant should keep agent/goal states inside the
        table, but a stale ``visibility.json`` or preprocessing mismatch
        would otherwise crash the eval mid-run).
        """
        ia = self.state_to_idx.get(state_a)
        ib = self.state_to_idx.get(state_b)
        if ia is None or ib is None:
            return 0.0
        if ia == ib:
            return 1.0
        key = (min(ia, ib), max(ia, ib))
        inter = self.overlap.get(key, 0.0)
        union = float(self.W_sums[ia] + self.W_sums[ib] - inter)
        if union <= 1e-9:
            return 0.0
        raw = inter / union
        if raw < FOV_IOU_THRESHOLD:
            return 0.0
        return (raw - FOV_IOU_THRESHOLD) / (1.0 - FOV_IOU_THRESHOLD)


def load_visibility(path: Path) -> VisibilityData:
    """Load ``visibility.json`` produced by preprocessing.

    Args:
        path: Path to ``visibility.json``.

    Returns:
        Populated :class:`VisibilityData`.

    Raises:
        FileNotFoundError: File does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"visibility.json not found: {path}. "
            "Run assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh"
        )

    with open(path) as f:
        data = json.load(f)

    state_to_idx: dict[tuple[int, int, int], int] = {
        (int(s[0]), int(s[1]), int(s[2])): i
        for i, s in enumerate(data["states"])
    }
    W_sums = np.asarray(data["W_sums"], dtype=np.float32)
    overlap: dict[tuple[int, int], float] = {}
    for key, v in data.get("overlap", {}).items():
        i_str, j_str = key.split(",")
        overlap[(int(i_str), int(j_str))] = float(v)

    return VisibilityData(state_to_idx=state_to_idx, W_sums=W_sums, overlap=overlap)


def load_visibility_for_variation(
    entry: AssetEntry, manifest_dir: Path,
) -> VisibilityData | None:
    """Load a variation's visibility table if the manifest entry has one.

    Args:
        entry: Manifest entry; ``meta["visibility"]`` is optional.
        manifest_dir: Directory of the manifest file.

    Returns:
        :class:`VisibilityData` if ``visibility`` is in entry meta, else ``None``.
        ``None`` makes ``fov_iou`` default to 0 for that variation.
    """
    vis_raw = entry.meta.get("visibility", "")
    if not vis_raw:
        return None
    return load_visibility(_resolve(vis_raw, manifest_dir))


# -- Lighting configuration ----------------------------------------------------

def configure_lighting(cfg: CameraRelocalizationEnvCfg, dataset_type: str) -> None:
    """Attach dataset-appropriate lights to ``cfg.scene``.

    Three lighting presets match the three supported scene sources:

    - ``interioragent``: USDs ship with their own lights — leave the scene dark.
    - ``internscenes-gen``: neutral dome + warm distant sun for procedural rooms.
    - ``scenesmith``: warm dome + a per-env sphere point light for authored rooms.

    The choice is dataset-wide, so mixing dataset types within one run is not
    supported (global dome / distant lights contaminate neighbouring envs).
    Parallel envs from the *same* dataset are fine.

    Args:
        cfg: Environment config, modified in-place before ``super().__init__``.
        dataset_type: One of ``"interioragent"``, ``"internscenes-gen"``,
            ``"scenesmith"``.

    Raises:
        ValueError: ``dataset_type`` is not one of the three supported presets.
    """
    if dataset_type not in ("interioragent", "internscenes-gen", "scenesmith"):
        raise ValueError(
            f"Unknown dataset_type: {dataset_type!r}. "
            "Expected one of: 'interioragent', 'internscenes-gen', 'scenesmith'."
        )

    vipr = cfg.visible_in_primary_ray

    if dataset_type == "interioragent":
        cfg.scene.dome_light = None
        cfg.scene.distant_light = None
        cfg.scene.point_light = None

    elif dataset_type == "internscenes-gen":
        cfg.scene.dome_light = AssetBaseCfg(
            prim_path="/World/CameraRelocalization_DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=2.0, exposure=10.0,
                color=(1.0, 1.0, 1.0),
                visible_in_primary_ray=vipr,
            ),
        )
        cfg.scene.distant_light = AssetBaseCfg(
            prim_path="/World/CameraRelocalization_DistantLight",
            spawn=sim_utils.DistantLightCfg(
                intensity=2.5, exposure=11.0, angle=0.53,
                color=(1.0, 1.0, 1.0),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                rot=euler_xyz_to_quat(25.0, 0.0, 160.0),
            ),
        )

    elif dataset_type == "scenesmith":
        cfg.scene.dome_light = AssetBaseCfg(
            prim_path="/World/CameraRelocalization_DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=1.3, exposure=9.5,
                color=(1.0, 0.855, 0.725),
                visible_in_primary_ray=vipr,
            ),
        )
        cfg.scene.point_light = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/CameraRelocalization_PointLight",
            spawn=sim_utils.SphereLightCfg(
                intensity=100000.0,
                color=(1.0, 1.0, 1.0),
                treat_as_point=True,
                radius=0.02,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(4.0, 1.0, 6.0)),
        )
