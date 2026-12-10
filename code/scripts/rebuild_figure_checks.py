"""Required local source/PDF checks for scientific-result figure rebuilds."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from figure_execution import run_required_check


def audit_export(source: Path, pdf: Path, qa: Path) -> dict[str, Any]:
    """Check syntax, rendered glyph floor and overlap candidates; fail on tool errors.

    Overlap warnings require visual review. A completed automatic check is not a
    visual-quality or scientific-validity certificate. All tools run locally.
    """
    tools = Path(__file__).resolve().parent / "figure_qa"
    commands = {
        "source": [tools / "validate_figure.py", source, "--json"],
        "pdf_text": [tools / "audit_pdf_text.py", pdf, "--min-pt", "5", "--json"],
        "collisions": [
            tools / "audit_figure_collisions.py",
            pdf,
            "--json-out",
            qa / "collisions.json",
            "--json",
        ],
    }
    results = {}
    for name, arguments in commands.items():
        process = run_required_check(
            [sys.executable, "-B", *[str(value) for value in arguments]],
            log_path=qa / (name + ".log"),
            timeout=60,
        )
        results[name] = json.loads(process.stdout)
    (qa / "automatic_checks.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return results
