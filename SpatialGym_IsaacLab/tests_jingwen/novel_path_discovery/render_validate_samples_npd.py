"""Render init / goal / waypoint first-person view for sample pairs (1 per tier) per scene.

Used by ``build_validate_pipeline_npd.py`` to embed visual confirmation of the
manifest pose → camera mapping AND the off-corridor waypoint that the
waypoint-k=1 demo gen produces (the visual signature of NPD's suboptimal demo
path). Run **one process per dataset** because lighting presets are
dataset-wide and ``/World/`` lights would collide otherwise.

Output filenames (under ``--out-dir``):

    {scene_id}_d{tier}_init.png
    {scene_id}_d{tier}_goal.png
    {scene_id}_d{tier}_waypoint.png

Usage::

    python render_validate_samples_npd.py \\
        --manifest /path/to/manifest_npd_<dataset>.json \\
        --out-dir /path/to/logs/validate_pipeline_npd/assets
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cam-res", type=int, default=384)
    # Note on RTX noise: Isaac Sim's path tracer samples per-frame stochastically
    # and does NOT accumulate across calls — two renders of the same pose
    # produce slightly different images even with heavy warmup. To guarantee
    # byte-identical output for shared poses (e.g. d1/d2 sample pairs that share
    # an init), we dedup by ``(scene, ix, iy, yaw)`` and reuse the rgb buffer
    # for all filenames pointing to the same pose. ``_sync_and_render`` itself
    # invokes ``cfg.num_render_warmup`` (=8) internal warmup frames so each
    # captured frame is reasonably converged within its own sample budget.
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    # IsaacSim must be alive before any spatial_gym imports.
    import gymnasium as gym  # noqa: E402
    import torch  # noqa: E402
    from PIL import Image  # noqa: E402

    import spatial_gym.environmental  # noqa: F401, E402  — registers gym IDs
    from spatial_gym.core.utils import to_uint8_rgb  # noqa: E402
    from spatial_gym.environmental.constants import PoseState  # noqa: E402
    from spatial_gym.environmental.novel_path_discovery.novel_path_discovery_env_cfg import (  # noqa: E402
        NovelPathDiscoveryEnvCfg,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    n_scenes = len(manifest["scenes"])
    if n_scenes == 0:
        print("[SKIP] empty manifest")
        return

    env_cfg = NovelPathDiscoveryEnvCfg()
    # ⚠ NOTE: ``select_and_flatten_assets(seed=...)`` calls ``rng.sample(pool,
    # num_variations)`` which **shuffles** the manifest order — so
    # ``manifest["scenes"][var_id]`` does NOT correspond to the scene at
    # ``env._var_data[var_id]``. We must rebuild the env's dedup'd unique
    # entries list to translate var_id → AssetEntry → correct scene_id.
    env_cfg.manifest = str(args.manifest)
    env_cfg.num_variations = n_scenes
    env_cfg.num_repeats = 1
    env_cfg.difficulty = 1
    env_cfg.camera_width = args.cam_res
    env_cfg.camera_height = args.cam_res
    env = gym.make("SpatialGym-NovelPathDiscovery-v0", cfg=env_cfg).unwrapped
    env.reset()

    # For each env (= one scene), pick first pair per tier and render
    # init / goal / waypoint first-person views. **Dedup by (pose)**: pairs
    # sometimes share an init / goal / waypoint pose across tiers (NPD pairs
    # sorted by goal_idx surface multiple inits at the same valid state).
    # Rendering the same pose twice would yield byte-different images (RTX
    # noise), so we render each unique pose once and reuse the buffer.
    # Mirror NovelPathDiscoveryEnv.__init__ dedup-by-id (line: ``unique_entries
    # = list({e.id: e for e in self._entries_per_env}.values())``). Both
    # ``_var_data`` and our scene_id lookup must use the same indexing.
    unique_entries = list({e.id: e for e in env._entries_per_env}.values())

    for env_idx in range(n_scenes):
        var_id = int(env._variation_ids[env_idx].item())
        entry = unique_entries[var_id]
        scene_id = entry.id
        pairs = env._var_data[var_id].pairs

        # Collect (tier, role, pose) tuples for this scene.
        jobs: list[tuple[int, str, tuple[int, int, int]]] = []
        for tier in (1, 2, 3):
            tier_pairs = [p for p in pairs if p["tier"] == tier]
            if not tier_pairs:
                print(f"  [SKIP] {scene_id} d{tier}: no pairs")
                continue
            sample = tier_pairs[0]
            for role in ("init", "goal", "waypoint"):
                ix, iy, yaw = sample[role]
                jobs.append((tier, role, (int(ix), int(iy), int(yaw))))

        # Render each unique pose once; cache rgb buffer. ``.copy()`` makes
        # the cached numpy array fully independent of any downstream PyTorch /
        # camera buffer reuse — without it, subsequent renders may overwrite
        # the host-side memory that the cached view points into.
        rendered: dict[tuple[int, int, int], "object"] = {}
        for tier, role, pose in jobs:
            out = args.out_dir / f"{scene_id}_d{tier}_{role}.png"
            if pose in rendered:
                rgb_arr = rendered[pose]
                Image.fromarray(rgb_arr).save(out)
                print(f"  {scene_id} d{tier} {role}: pose={pose} → {out.name} (dedup)", flush=True)
                continue
            ix, iy, yaw = pose
            env.set_states([PoseState(ix, iy, yaw)], env_ids=[env_idx])
            env.commit_states(env_ids=torch.tensor([env_idx], device=env.device))
            env._sync_and_render()
            rgb = to_uint8_rgb(env.scene["camera"].data.output["rgb"][..., :3])
            rgb_arr = rgb[env_idx].cpu().numpy().copy()
            rendered[pose] = rgb_arr
            Image.fromarray(rgb_arr).save(out)
            print(f"  {scene_id} d{tier} {role}: pose={pose} → {out.name}", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
