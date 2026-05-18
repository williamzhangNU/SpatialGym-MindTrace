"""Scene-time utilities shared by environmental-scale navigation tasks.

Everything that runs **once at env setup** (or once per variation at first
load): per-variation walkable / visibility data structures, JSON loaders,
and dataset-aware lighting. Runtime batched kinematics live in
:mod:`.navigation`.

Public API:

- :class:`WalkableData` / :class:`VisibilityData`: per-variation dataclasses.
  :meth:`VisibilityData.score` returns a similarity score between two camera
  states (thresholded weighted FOV-IoU).
- :func:`load_walkable_data` / :func:`load_visibility`: low-level JSON loaders.
- :func:`load_variation` / :func:`load_visibility_for_variation` /
  :func:`load_valid_states`: convenience wrappers that resolve manifest entry
  paths. ``load_valid_states`` reads preprocess phase-1's omni-filtered +
  best-yaw subset for use as FD-MC init pool.
- :func:`configure_lighting`: dataset-aware lighting preset (interioragent /
  internscenes-gen / scenesmith).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import isaaclab.sim as sim_utils
import numpy as np
from isaaclab.assets import AssetBaseCfg

from spatial_gym.core.assets import AssetEntry
from spatial_gym.core.utils.rotation import euler_xyz_to_quat


# Weighted-FOV-IoU rescaling threshold for :meth:`VisibilityData.score`.
# Raw IoUs below this are treated as 0; values above are linearly rescaled
# to ``[0, 1]``. Calibrated from CR's test_subset pair distribution (T=0.5 ≈
# p95 of stored pairs): below this views barely overlap, no partial credit.
FOV_IOU_THRESHOLD: float = 0.5


# -- Walkable grid -------------------------------------------------------------

@dataclass
class WalkableData:
    """Pre-computed navigation data for a single scene variation.

    Attributes:
        cells: Walkable grid cells as ``(ix, iy)`` integer indices.
        adjacency: Per-cell adjacency mask ``{(ix, iy): [east, north, west, south]}``
            where each bool indicates whether moving one cell in that
            direction stays inside the walkable region.
        pairs: Precomputed (init, goal) navigation pairs. Each entry is a
            dict; field names are task-defined (see each task's
            ``pairs.json`` schema in its preprocess script).
        step: Grid cell size in metres.
    """

    cells: set[tuple[int, int]]
    adjacency: dict[tuple[int, int], list[int]]
    pairs: list[dict]
    step: float


def _resolve(raw: str, manifest_dir: Path) -> Path:
    """Resolve a manifest path relative to the manifest directory.

    Manifest entry paths must be relative — the generator (``generate_camera_reloc_manifest.py``)
    enforces this so the data dir stays portable. Absolute paths in entries are
    rejected here for symmetry; regenerate the manifest if you hit this.
    """
    p = Path(raw)
    if p.is_absolute():
        raise ValueError(
            f"Manifest entry path is absolute: {raw!r}. "
            "Manifest entries must be relative to the manifest directory; "
            "regenerate the manifest with generate_camera_reloc_manifest.py."
        )
    return (manifest_dir / p).resolve()


def load_walkable_data(walkable_path: Path, pairs_path: Path) -> WalkableData:
    """Load walkable cells + task pairs from preprocessed JSON files.

    Args:
        walkable_path: Path to ``walkable_cells.json`` (cells + adjacency + step).
        pairs_path: Path to the task's ``pairs.json`` (per-task subdir under
            the scene root, e.g. ``<scene>/camera_relocalization/pairs.json``).

    Returns:
        Populated :class:`WalkableData`. ``pairs`` field carries raw dicts —
        task code interprets the dict schema.

    Raises:
        FileNotFoundError: Either file does not exist.
    """
    if not walkable_path.exists():
        raise FileNotFoundError(f"walkable_cells.json not found: {walkable_path}")
    if not pairs_path.exists():
        raise FileNotFoundError(f"pairs file not found: {pairs_path}")

    with open(walkable_path) as f:
        wdata = json.load(f)
    with open(pairs_path) as f:
        pairs_data = json.load(f)

    cells = {(c[0], c[1]) for c in wdata["cells"]}
    adjacency = {
        (int(k.split(",")[0]), int(k.split(",")[1])): v
        for k, v in wdata.get("adjacency", {}).items()
    }
    pairs = list(pairs_data.get("pairs", []))
    return WalkableData(cells=cells, adjacency=adjacency, pairs=pairs, step=wdata["step"])


def load_variation(entry: AssetEntry, manifest_dir: Path) -> WalkableData:
    """Resolve manifest paths and load one variation's :class:`WalkableData`.

    Args:
        entry: Manifest entry with ``meta["walkable_cells"]`` and ``meta["pairs"]``
            (paths relative to ``manifest_dir``).
        manifest_dir: Directory of the manifest file.

    Returns:
        Populated :class:`WalkableData`.
    """
    walkable_path = _resolve(entry.meta.get("walkable_cells", ""), manifest_dir)
    pairs_path = _resolve(entry.meta.get("pairs", ""), manifest_dir)
    data = load_walkable_data(walkable_path, pairs_path)
    print(
        f"[load_variation] {entry.id}: "
        f"{len(data.cells)} walkable, {len(data.pairs)} pairs (step={data.step}m)"
    )
    return data


def load_valid_states(entry: AssetEntry, manifest_dir: Path) -> list[tuple[int, int, int]]:
    """Load preprocess phase-1 omni-filtered + best-yaw states for one variation.

    Reads ``pair_candidates.json`` (sibling of ``walkable_cells.json``) and slices
    ``states`` by ``valid_state_indices`` — the post-``omni_vis ≥ 150`` filter +
    ``argmax_y W_sums`` best-yaw winners. One ``(ix, iy, yaw_idx)`` per valid cell.

    Use this for FD-MC ``sample_state`` so init poses don't land in dead corners
    or face walls (raw ``walkable_cells`` × random yaw ignores the quality filter
    that phase-1 already applied).
    """
    walkable_path = _resolve(entry.meta.get("walkable_cells", ""), manifest_dir)
    pc_path = walkable_path.parent / "pair_candidates.json"
    if not pc_path.exists():
        raise FileNotFoundError(
            f"pair_candidates.json not found at {pc_path} — "
            f"rerun phase-1 preprocess (precompute_state_graph.py)."
        )
    with open(pc_path) as f:
        data = json.load(f)
    states = data["states"]
    valid_idx = data["valid_state_indices"]
    return [(int(states[i][0]), int(states[i][1]), int(states[i][2])) for i in valid_idx]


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

    def score(
        self,
        state_a: tuple[int, int, int],
        state_b: tuple[int, int, int],
    ) -> float:
        """Similarity score between two camera states in ``[0, 1]``.

        Weighted FOV-IoU thresholded by :data:`FOV_IOU_THRESHOLD` and
        linearly rescaled. Returns ``0.0`` if either state is missing
        from :attr:`state_to_idx` (defensive: a stale ``visibility.json``
        would otherwise crash mid-run).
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
        raise FileNotFoundError(f"visibility.json not found: {path}")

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

class _LightableSceneCfg(Protocol):
    """Scene-cfg slots :func:`configure_lighting` writes into."""

    dome_light: AssetBaseCfg | None
    distant_light: AssetBaseCfg | None
    point_light: AssetBaseCfg | None


class _LightableEnvCfg(Protocol):
    """Env-cfg shape :func:`configure_lighting` reads from / writes into."""

    visible_in_primary_ray: bool
    scene: _LightableSceneCfg


def configure_lighting(
    cfg: _LightableEnvCfg, dataset_type: str, *, prim_prefix: str,
) -> None:
    """Attach dataset-appropriate lights to ``cfg.scene``.

    Three lighting presets match the three supported scene sources:

    - ``interioragent``: USDs ship with their own lights — leave the scene dark.
    - ``internscenes-gen``: neutral dome + warm distant sun for procedural rooms.
    - ``scenesmith``: warm dome + a per-env sphere point light for authored rooms.

    The choice is dataset-wide, so mixing dataset types within one run is not
    supported (global dome / distant lights contaminate neighbouring envs).
    Parallel envs from the *same* dataset are fine.

    Args:
        cfg: Environment config with ``visible_in_primary_ray: bool`` and
            ``scene.{dome_light, distant_light, point_light}`` slots. Modified
            in-place before ``super().__init__``.
        dataset_type: One of ``"interioragent"``, ``"internscenes-gen"``,
            ``"scenesmith"``.
        prim_prefix: Task name prefix for created light prims (e.g.
            ``"CameraRelocalization"`` → ``/World/CameraRelocalization_DomeLight``).
            Required so cross-task runs don't collide on prim path.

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
            prim_path=f"/World/{prim_prefix}_DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=2.0, exposure=10.0,
                color=(1.0, 1.0, 1.0),
                visible_in_primary_ray=vipr,
            ),
        )
        cfg.scene.distant_light = AssetBaseCfg(
            prim_path=f"/World/{prim_prefix}_DistantLight",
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
            prim_path=f"/World/{prim_prefix}_DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=1.3, exposure=9.5,
                color=(1.0, 0.855, 0.725),
                visible_in_primary_ray=vipr,
            ),
        )
        cfg.scene.point_light = AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{prim_prefix}_PointLight",
            spawn=sim_utils.SphereLightCfg(
                intensity=100000.0,
                color=(1.0, 1.0, 1.0),
                treat_as_point=True,
                radius=0.02,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(4.0, 1.0, 6.0)),
        )
