"""SpatialGym asset generation entry point.

See ``assets/utils/README.md`` for usage and per-type flags.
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
