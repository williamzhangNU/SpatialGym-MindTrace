"""SpatialGym asset generation entry point.

Usage (from SpatialGym_IsaacLab/)::

    python assets/utils/generate_asset.py clevr            -o assets/data/clevr_objects   -n 150 -d 1 2 3 --manifest
    python assets/utils/generate_asset.py random_blocks    -o assets/data/random_shapes   -n 50  -d 1     --manifest
    python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 100

Run ``python assets/utils/generate_asset.py <type> --help`` for per-type options.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generators import clevr, random_blocks, spatial_relation

_GENERATORS = {
    "clevr":            clevr,
    "random_blocks":    random_blocks,
    "spatial_relation": spatial_relation,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SpatialGym USD assets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="type", metavar="TYPE", required=True)
    clevr.add_args(            sub.add_parser("clevr",            help="CLEVR multi-object scenes (perspective-taking / mental-rotation)"))
    random_blocks.add_args(    sub.add_parser("random_blocks",    help="Random connected-block shapes (mental-rotation)"))
    spatial_relation.add_args( sub.add_parser("spatial_relation", help="Spatial relation scene pairs (targets + background)"))

    args = parser.parse_args()
    _GENERATORS[args.type].run(args)


if __name__ == "__main__":
    main()
