"""Exercise the quality CLI against tiny invented sources and external work roots."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import check_project


def _inventory(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def _quality_fixture(root: Path) -> None:
    package = Path(check_project.__file__).resolve().parents[2]
    for name in (
        "code/scripts/check_project.py",
        "code/scripts/project_runtime.py",
        "pyproject.toml",
        ".flake8",
    ):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package / name, target)
    config = root / "code/configs"
    config.mkdir()
    (config / "code_quality_baseline.json").write_text(
        json.dumps({"unchanged_legacy_sources": {}}), encoding="utf-8"
    )
    (root / "code/src").mkdir()
    (root / "code/src/example.py").write_text(
        "def double(value: int) -> int:\n    return 2 * value\n", encoding="utf-8"
    )
    (root / "code/tests").mkdir()
    (root / "code/tests/test_example.py").write_text(
        "from example import double\n\n\ndef test_double() -> None:\n"
        "    assert double(3) == 6\n",
        encoding="utf-8",
    )


def test_external_quality_root_keeps_actual_tools_and_fallback_pytest_out_of_source(
    tmp_path: Path,
) -> None:
    """Use real Black/isort/Flake8/mypy/pytest; no paper data or numerical fitting."""
    source, work = tmp_path / "source", tmp_path / "external work"
    _quality_fixture(source)
    before = _inventory(source)
    environment = dict(os.environ)
    environment.pop("PAPER2_CACHE_ROOT", None)
    environment.pop("PYTHONPATH", None)
    # The invented fixture has its own tests, rather than the paper's conftest.
    environment.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(source / "code/scripts/check_project.py"),
            "--output-root",
            str(work),
        ],
        cwd=source,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads(result.stdout)
    report_path = work / receipt["report"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert {item["check"] for item in report["checks"]} == {
        "public_contracts",
        "black",
        "isort",
        "flake8",
        "mypy",
        "tests",
    }
    assert all(item["status"] == "PASS" for item in report["checks"])
    assert _inventory(source) == before
    assert not (source / ".local").exists()
    assert (work / ".local/cache/mypy").is_dir()
    recorded_work = Path(report["test_work_directory"])
    test_work = recorded_work if recorded_work.is_absolute() else work / recorded_work
    assert (test_work / "cache").is_dir()
    assert test_work.parent == work / ".local/tmp"
    assert len(test_work.name) == 9 and test_work.name.startswith("q")


def test_quality_output_respects_an_explicit_cache_root(tmp_path: Path) -> None:
    """An explicit cache destination is independent of the report destination."""
    source, work, cache = tmp_path / "source", tmp_path / "reports", tmp_path / "cache"
    _quality_fixture(source)
    before = _inventory(source)
    environment = {**os.environ, "PAPER2_CACHE_ROOT": str(cache)}
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(source / "code/scripts/check_project.py"),
            "--output-root",
            str(work),
            "--skip-tests",
        ],
        cwd=source,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads(result.stdout)
    report = json.loads((work / receipt["report"]).read_text(encoding="utf-8"))
    assert report["status"] == "WARNING"
    assert [item["check"] for item in report["checks"] if item["status"] == "WARNING"] == ["tests"]
    assert (cache / "cache/mypy").is_dir()
    assert not (work / ".local").exists()
    assert _inventory(source) == before
