#!/usr/bin/env python3
"""
Convert SceneSmith scenes to USD format for Isaac Sim.

This script converts SceneSmith scene directories (containing house.dmd.yaml)
to USD format using the SceneSmith export script. It also fixes the USD files
for Isaac Sim compatibility.

Usage:
    # Convert a single scene
    python convert_scenesmith_to_usd.py /path/to/scene_047

    # Convert all scenes in a directory
    python convert_scenesmith_to_usd.py /path/to/scenesmith/data/House --recursive

    # Skip USD export if already exists
    python convert_scenesmith_to_usd.py /path/to/scene_047 --skip-if-exists
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def find_scenesmith_scenes(base_path: Path, recursive: bool = False) -> List[Path]:
    """Find SceneSmith scene directories.

    A scene directory should contain:
    - combined_house/house.dmd.yaml or combined_house/house_state.json

    Args:
        base_path: Base directory to search
        recursive: Whether to search recursively

    Returns:
        List of scene directory paths
    """
    scenes = []
    if recursive:
        # Search for house.dmd.yaml or house_state.json
        for dmd_file in base_path.rglob("combined_house/house.dmd.yaml"):
            scenes.append(dmd_file.parent.parent)
        for state_file in base_path.rglob("combined_house/house_state.json"):
            scene_dir = state_file.parent.parent
            if scene_dir not in scenes:
                scenes.append(scene_dir)
    else:
        # Check if base_path itself is a scene
        dmd_path = base_path / "combined_house" / "house.dmd.yaml"
        state_path = base_path / "combined_house" / "house_state.json"
        if dmd_path.exists() or state_path.exists():
            scenes.append(base_path)
        else:
            # Check immediate subdirectories
            for subdir in base_path.iterdir():
                if subdir.is_dir():
                    dmd_path = subdir / "combined_house" / "house.dmd.yaml"
                    state_path = subdir / "combined_house" / "house_state.json"
                    if dmd_path.exists() or state_path.exists():
                        scenes.append(subdir)

    return sorted(set(scenes))


def check_export_script(export_script_path: Optional[Path] = None) -> Path:
    """Find the SceneSmith export script.

    Args:
        export_script_path: Optional explicit path to export script

    Returns:
        Path to export script

    Raises:
        FileNotFoundError: If script not found
    """
    if export_script_path:
        if export_script_path.exists():
            return export_script_path
        raise FileNotFoundError(f"Export script not found: {export_script_path}")

    # Try common locations
    script_name = "export_scene_to_mujoco.py"
    candidates = [
        Path(__file__).parent.parent.parent.parent.parent
        / "Data"
        / "scene_assets"
        / "scenesmith"
        / "scripts"
        / script_name,
        Path("/home/user/jingwen/Data/scene_assets/scenesmith/scripts") / script_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find {script_name}. Please specify with --export-script"
    )


def check_fix_script(fix_script_path: Optional[Path] = None) -> Path:
    """Find the SceneSmith USD fix script.

    Args:
        fix_script_path: Optional explicit path to fix script

    Returns:
        Path to fix script

    Raises:
        FileNotFoundError: If script not found
    """
    if fix_script_path:
        if fix_script_path.exists():
            return fix_script_path
        raise FileNotFoundError(f"Fix script not found: {fix_script_path}")

    # Try common locations
    script_name = "fix_usd_isaac_sim.py"
    candidates = [
        Path(__file__).parent.parent.parent.parent.parent
        / "Data"
        / "scene_assets"
        / "scenesmith"
        / "scripts"
        / script_name,
        Path("/home/user/jingwen/Data/scene_assets/scenesmith/scripts") / script_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find {script_name}. Please specify with --fix-script"
    )


def find_scenesmith_venv(scenesmith_dir: Optional[Path] = None) -> Optional[Path]:
    """Find SceneSmith virtual environment.

    Args:
        scenesmith_dir: Optional SceneSmith directory path

    Returns:
        Path to venv if found, None otherwise
    """
    if scenesmith_dir is None:
        # Try common locations
        candidates = [
            Path("/home/user/jingwen/Data/scene_assets/scenesmith"),
        ]
        for candidate in candidates:
            if candidate and (candidate / ".venv" / "bin" / "python").exists():
                return candidate / ".venv"
    else:
        venv_path = scenesmith_dir / ".venv"
        if (venv_path / "bin" / "python").exists():
            return venv_path

    return None


def export_scene_to_usd(
    scene_dir: Path,
    export_script: Path,
    skip_if_exists: bool = False,
    mujoco_venv: Optional[Path] = None,
    scenesmith_venv: Optional[Path] = None,
) -> bool:
    """Export a SceneSmith scene to USD format.

    Args:
        scene_dir: Scene directory path
        export_script: Path to export_scene_to_mujoco.py
        skip_if_exists: Skip if USD already exists
        mujoco_venv: Optional path to mujoco venv (for USD export)
        scenesmith_venv: Optional path to SceneSmith venv

    Returns:
        True if export succeeded or was skipped, False otherwise
    """
    usd_dir = scene_dir / "mujoco" / "usd"

    # Check if USD already exists
    if skip_if_exists and usd_dir.exists():
        # Check if any USD file exists
        if any(usd_dir.glob("*.usda")) or any(usd_dir.glob("*.usdc")):
            logger.info(f"USD already exists for {scene_dir.name}, skipping export")
            return True

    logger.info(f"Exporting scene to USD: {scene_dir.name}")

    # Determine Python interpreter
    # Priority: mujoco_venv > scenesmith_venv > current python
    python_cmd = sys.executable
    if mujoco_venv:
        python_cmd = str(mujoco_venv / "bin" / "python")
    elif scenesmith_venv:
        python_cmd = str(scenesmith_venv / "bin" / "python")
        logger.info(f"Using SceneSmith venv: {scenesmith_venv}")

    # Check if house_state.json exists, if not, check for house.dmd.yaml
    house_state = scene_dir / "combined_house" / "house_state.json"
    house_dmd = scene_dir / "combined_house" / "house.dmd.yaml"
    
    if not house_state.exists() and house_dmd.exists():
        logger.warning(
            f"house_state.json not found, but house.dmd.yaml exists. "
            f"The export script requires house_state.json. "
            f"You may need to regenerate the scene or use a different export method."
        )

    # Run export script
    cmd = [
        python_cmd,
        str(export_script),
        str(scene_dir),
        "--usd",
        "--skip-validation",  # Skip MuJoCo validation to speed up
    ]

    try:
        # Set working directory to SceneSmith root to ensure proper imports
        scenesmith_root = export_script.parent.parent
        result = subprocess.run(
            cmd,
            cwd=scenesmith_root,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            logger.error(f"Export failed for {scene_dir.name}:")
            if result.stdout:
                logger.error("STDOUT:")
                logger.error(result.stdout)
            if result.stderr:
                logger.error("STDERR:")
                logger.error(result.stderr)
            return False

        logger.info(f"✓ Successfully exported {scene_dir.name} to USD")
        return True

    except Exception as e:
        logger.error(f"Exception during export for {scene_dir.name}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def fix_usd_for_isaac_sim(
    scene_dir: Path, fix_script: Path, mujoco_venv: Optional[Path] = None
) -> bool:
    """Fix USD files for Isaac Sim compatibility.

    Args:
        scene_dir: Scene directory path
        fix_script: Path to fix_usd_isaac_sim.py
        mujoco_venv: Optional path to mujoco venv

    Returns:
        True if fix succeeded, False otherwise
    """
    usd_dir = scene_dir / "mujoco" / "usd"
    if not usd_dir.exists():
        logger.warning(f"USD directory not found: {usd_dir}")
        return False

    physics_file = usd_dir / "Payload" / "Physics.usda"
    if not physics_file.exists():
        logger.warning(f"Physics.usda not found: {physics_file}")
        return False

    logger.info(f"Fixing USD for Isaac Sim: {scene_dir.name}")

    # Determine Python interpreter
    python_cmd = sys.executable
    if mujoco_venv:
        python_cmd = str(mujoco_venv / "bin" / "python")

    # Run fix script
    cmd = [python_cmd, str(fix_script), str(usd_dir)]

    try:
        result = subprocess.run(
            cmd,
            cwd=fix_script.parent,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            logger.error(f"Fix failed for {scene_dir.name}:")
            logger.error(result.stderr)
            return False

        logger.info(f"✓ Successfully fixed USD for {scene_dir.name}")
        return True

    except Exception as e:
        logger.error(f"Exception during fix for {scene_dir.name}: {e}")
        return False


def convert_scene(
    scene_dir: Path,
    export_script: Path,
    fix_script: Path,
    skip_if_exists: bool = False,
    skip_export: bool = False,
    skip_fix: bool = False,
    mujoco_venv: Optional[Path] = None,
    scenesmith_venv: Optional[Path] = None,
) -> bool:
    """Convert a single scene to USD format.

    Args:
        scene_dir: Scene directory path
        export_script: Path to export script
        fix_script: Path to fix script
        skip_if_exists: Skip export if USD already exists
        skip_export: Skip export step entirely
        skip_fix: Skip fix step entirely
        mujoco_venv: Optional path to mujoco venv

    Returns:
        True if conversion succeeded, False otherwise
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing scene: {scene_dir}")
    logger.info(f"{'='*80}")

    # Step 1: Export to USD
    if not skip_export:
        success = export_scene_to_usd(
            scene_dir=scene_dir,
            export_script=export_script,
            skip_if_exists=skip_if_exists,
            mujoco_venv=mujoco_venv,
            scenesmith_venv=scenesmith_venv,
        )
        if not success:
            return False
    else:
        logger.info("Skipping export step")

    # Step 2: Fix USD for Isaac Sim
    if not skip_fix:
        success = fix_usd_for_isaac_sim(
            scene_dir=scene_dir, fix_script=fix_script, mujoco_venv=mujoco_venv
        )
        if not success:
            logger.warning(f"Fix step failed for {scene_dir.name}, but continuing")
    else:
        logger.info("Skipping fix step")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert SceneSmith scenes to USD format for Isaac Sim"
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a scene directory or parent directory containing scenes",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Search recursively for scenes",
    )
    parser.add_argument(
        "--export-script",
        type=Path,
        default=None,
        help="Path to export_scene_to_mujoco.py (auto-detected if not specified)",
    )
    parser.add_argument(
        "--fix-script",
        type=Path,
        default=None,
        help="Path to fix_usd_isaac_sim.py (auto-detected if not specified)",
    )
    parser.add_argument(
        "--skip-if-exists",
        action="store_true",
        help="Skip export if USD already exists",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Skip export step (only run fix)",
    )
    parser.add_argument(
        "--skip-fix",
        action="store_true",
        help="Skip fix step (only run export)",
    )
    parser.add_argument(
        "--mujoco-venv",
        type=Path,
        default=None,
        help="Path to mujoco export venv (if using separate venv for USD export)",
    )
    parser.add_argument(
        "--scenesmith-venv",
        type=Path,
        default=None,
        help="Path to SceneSmith venv (auto-detected if not specified)",
    )

    args = parser.parse_args()

    # Find scenes
    scenes = find_scenesmith_scenes(args.path, recursive=args.recursive)
    if not scenes:
        logger.error(f"No SceneSmith scenes found at {args.path}")
        sys.exit(1)

    logger.info(f"Found {len(scenes)} scene(s) to convert")

    # Find scripts
    try:
        export_script = check_export_script(args.export_script)
        logger.info(f"Using export script: {export_script}")
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    try:
        fix_script = check_fix_script(args.fix_script)
        logger.info(f"Using fix script: {fix_script}")
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    # Find SceneSmith venv if not specified
    scenesmith_venv = args.scenesmith_venv
    if scenesmith_venv is None:
        scenesmith_root = export_script.parent.parent
        scenesmith_venv = find_scenesmith_venv(scenesmith_root)
        if scenesmith_venv:
            logger.info(f"Auto-detected SceneSmith venv: {scenesmith_venv}")
        else:
            logger.warning(
                "SceneSmith venv not found. You may need to activate it manually "
                "or specify with --scenesmith-venv"
            )

    # Convert each scene
    success_count = 0
    for scene_dir in scenes:
        success = convert_scene(
            scene_dir=scene_dir,
            export_script=export_script,
            fix_script=fix_script,
            skip_if_exists=args.skip_if_exists,
            skip_export=args.skip_export,
            skip_fix=args.skip_fix,
            mujoco_venv=args.mujoco_venv,
            scenesmith_venv=scenesmith_venv,
        )
        if success:
            success_count += 1

    logger.info(f"\n{'='*80}")
    logger.info(f"Conversion complete: {success_count}/{len(scenes)} scenes succeeded")
    logger.info(f"{'='*80}")

    if success_count < len(scenes):
        sys.exit(1)


if __name__ == "__main__":
    main()

