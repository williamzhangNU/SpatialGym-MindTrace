"""Render init+goal first-person view for sample pairs (1 per tier) per scene.

Used by ``build_validate_pipeline_html.py`` to embed visual confirmation of
manifest pose → camera mapping. Run **one process per dataset** because
lighting presets are dataset-wide.

Usage::

    python render_validate_samples.py --manifest /path/to/manifest_<dataset>.json \\
        --out-dir /path/to/logs/validate_pipeline/assets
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
    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (  # noqa: E402
        CameraRelocalizationEnvCfg,
    )
    from spatial_gym.environmental.constants import PoseState  # noqa: E402

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    n_scenes = len(manifest["scenes"])
    if n_scenes == 0:
        print("[SKIP] empty manifest"); return

    env_cfg = CameraRelocalizationEnvCfg()
    env_cfg.manifest = str(args.manifest)
    env_cfg.num_variations = n_scenes
    env_cfg.num_repeats = 1
    env_cfg.difficulty = 1
    env_cfg.camera_width = args.cam_res
    env_cfg.camera_height = args.cam_res
    env = gym.make("SpatialGym-CameraRelocalization-v0", cfg=env_cfg).unwrapped
    env.reset()

    # For each env (= one scene), pick first pair per tier and render init+goal.
    for env_idx in range(n_scenes):
        var_id = int(env.variation_ids[env_idx].item())
        entry = manifest["scenes"][var_id]
        scene_id = entry["id"]
        pairs = env._var_data[var_id].pairs
        for tier in (1, 2, 3):
            tier_pairs = [p for p in pairs if p["tier"] == tier]
            if not tier_pairs:
                print(f"  [SKIP] {scene_id} d{tier}: no pairs")
                continue
            sample = tier_pairs[0]
            for role in ("init", "goal"):
                ix, iy, yaw = sample[role]
                env.set_states([PoseState(ix, iy, yaw)], env_ids=[env_idx])
                env.commit_states(env_ids=torch.tensor([env_idx], device=env.device))
                env._sync_and_render()
                rgb = to_uint8_rgb(env.scene["camera"].data.output["rgb"][..., :3])
                img = Image.fromarray(rgb[env_idx].cpu().numpy())
                out = args.out_dir / f"{scene_id}_d{tier}_{role}.png"
                img.save(out)
                print(f"  {scene_id} d{tier} {role}: ({ix},{iy},yaw={yaw}) → {out.name}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
