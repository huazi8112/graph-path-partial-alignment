"""Check a local plotting source; this does not execute or validate its science."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figure_qa.portable_checks import emit, source_report  # noqa: E402


def main() -> int:
    """Run the source-only check without a network connection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    return emit(source_report(args.source))


if __name__ == "__main__":
    raise SystemExit(main())
