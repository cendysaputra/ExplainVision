"""Command-line entry point: ``explainvision`` or ``python -m explainvision``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from explainvision import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="explainvision",
        description="See why an image classifier made its prediction.",
    )
    parser.add_argument("--version", action="version", version=f"explainvision {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
