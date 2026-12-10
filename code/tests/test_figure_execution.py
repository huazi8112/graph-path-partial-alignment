"""Failures from required figure checks must retain evidence and abort export."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from figure_execution import run_required_check


def test_failed_check_keeps_stdout_and_stderr(tmp_path: Path) -> None:
    """An actual child failure propagates after its diagnostic text is saved."""
    log = tmp_path / "failed_check.log"
    with pytest.raises(subprocess.CalledProcessError) as raised:
        run_required_check(
            [
                sys.executable,
                "-c",
                "import sys;print('input mismatch');print('bad',file=sys.stderr);sys.exit(7)",
            ],
            log_path=log,
        )
    assert raised.value.returncode == 7
    assert "input mismatch" in log.read_text(encoding="utf-8")
    assert "bad" in log.read_text(encoding="utf-8")


def test_successful_check_keeps_explicit_warning(tmp_path: Path) -> None:
    """A warning with exit zero remains visible rather than being removed."""
    log = tmp_path / "warning.log"
    result = run_required_check(
        [sys.executable, "-c", "print('WARNING: manual inspection pending')"], log_path=log
    )
    assert result.returncode == 0
    assert "WARNING" in log.read_text(encoding="utf-8")
