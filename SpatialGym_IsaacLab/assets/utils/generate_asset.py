"""SpatialGym asset generation entry point.

Usage (from SpatialGym_IsaacLab/)::

    python assets/utils/generate_asset.py clevr            -o assets/data/clevr_objects    -n 150 -d 1 2 3 --manifest
    python assets/utils/generate_asset.py random_blocks    -o assets/data/random_shapes    -n 50  -d 1     --manifest
    python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 100
    python assets/utils/generate_asset.py voxelize         -o assets/data/figural/voxel    --input assets/data/figural/assets --workers 4

Run ``python assets/utils/generate_asset.py <type> --help`` for per-type options.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generators import GENERATORS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SpatialGym USD assets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="type", metavar="TYPE", required=True)
    for name, (module, help_text) in GENERATORS.items():
        module.add_args(sub.add_parser(name, help=help_text))

    args = parser.parse_args()
    GENERATORS[args.type][0].run(args)


if __name__ == "__main__":
    main()
