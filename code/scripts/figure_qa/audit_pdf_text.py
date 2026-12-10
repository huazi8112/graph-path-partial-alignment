"""Check extractable PDF text sizes and page bounds locally."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figure_qa.portable_checks import emit, pdf_text_report  # noqa: E402


def main() -> int:
    """Run the bounded PDF text audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--min-pt", type=float, default=6.5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    return emit(pdf_text_report(args.pdf, args.min_pt))


if __name__ == "__main__":
    raise SystemExit(main())
