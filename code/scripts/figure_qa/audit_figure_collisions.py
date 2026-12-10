"""Find PDF text overlap candidates; retain the requirement for visual review."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figure_qa.portable_checks import collision_report, emit  # noqa: E402


def main() -> int:
    """Write a local report that explicitly states its incomplete visual coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    return emit(collision_report(args.pdf), args.json_out)


if __name__ == "__main__":
    raise SystemExit(main())
