"""Run required local figure checks with retained logs and checked exit status."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Sequence


def run_required_check(
    command: Sequence[str], *, log_path: Path, timeout: float = 90
) -> subprocess.CompletedProcess[str]:
    """Execute a local check; retain UTF-8 output before propagating a failure.

    This does not classify visual quality. A nonzero tool exit always aborts the
    calling export rather than leaving a success message beside a failed log.
    """
    try:
        result = subprocess.run(
            list(command),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        chunks = [error.stdout or b"", error.stderr or b""]
        output = "".join(
            value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
            for value in chunks
        )
        log_path.write_text(output + "\nCHECK TIMED OUT\n", encoding="utf-8")
        raise
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    result.check_returncode()
    return result
