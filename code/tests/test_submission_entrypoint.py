"""Admission and dispatch tests with invented files; no external data or fitting."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import reproduce
from reproduce import check_data, member, task_command


def test_plain_package_check_does_not_create_bytecode(tmp_path: Path) -> None:
    """Exercise a real plain-Python parent and its package-check subprocess."""
    sources = (
        "reproduce.py",
        "code/scripts/workflow_initialization.py",
        "code/scripts/project_runtime.py",
        "code/scripts/check_public_source.py",
    )
    for name in sources:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reproduce.ROOT / name, target)
    manifest = "".join(
        hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() + "  " + name + "\n"
        for name in sorted(sources)
    )
    (tmp_path / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
    environment = dict(os.environ)
    for name in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX", "PYTHONPATH"):
        environment.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(tmp_path / "reproduce.py"), "check-package"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["status"] == "PASS"
    assert not list(tmp_path.rglob("*.pyc"))


def test_resource_paths_cannot_escape_selected_root(tmp_path: Path) -> None:
    for name in ("../private.json", "/absolute/file", "C:" + "/Users/" + "example/file", "a\\b"):
        with pytest.raises(ValueError):
            member(tmp_path, name)


def test_data_hash_detects_same_length_changes(tmp_path: Path) -> None:
    configs = tmp_path / "code/configs"
    configs.mkdir(parents=True)
    payload = b"synthetic"
    source = tmp_path / "input.bin"
    source.write_bytes(payload)
    (configs / "data_sources.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": "input.bin",
                        "family": "fixture",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert check_data(tmp_path, tmp_path, True)["status"] == "PASS"
    source.write_bytes(b"modified!")
    assert check_data(tmp_path, tmp_path, False)["status"] == "PASS"
    assert check_data(tmp_path, tmp_path, True)["files"][0]["status"] == "HASH_MISMATCH"
    source.unlink()
    assert check_data(tmp_path, tmp_path, True)["files"][0]["status"] == "MISSING"


def test_frozen_dispatch_keeps_task_arguments_as_separate_values(tmp_path: Path) -> None:
    task = {"entrypoint": "code/scripts/frozen/fixture/score.py", "adapter": "frozen"}
    arguments = ["--resource-root", "folder with spaces", "--", "score"]
    command = task_command(tmp_path, task, "selected-python", arguments)
    assert command[:2] == ["selected-python", "-B"]
    assert command[3:5] == ["--task", "fixture/score.py"]
    assert command[5:] == arguments


def test_plain_dispatch_uses_the_selected_script_and_interpreter(tmp_path: Path) -> None:
    command = task_command(
        tmp_path, {"entrypoint": "code/scripts/score.py"}, "python-310", ["--help"]
    )
    assert command == ["python-310", "-B", str(tmp_path / "code/scripts/score.py"), "--help"]


def test_demo_does_not_require_test_only_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def capture(
        command: list[str], root: Path = reproduce.ROOT, *, cache_root: Path | None = None
    ) -> int:
        commands.append(command)
        return 0

    monkeypatch.setattr(sys, "argv", ["reproduce.py", "demo", "--output", str(tmp_path / "replay")])
    monkeypatch.setattr(reproduce, "execute", capture)
    assert reproduce.main() == 0
    assert "verify_s10_minimal.py" in commands[0][3]
    assert "--require-optional" not in commands[0]


def test_full_test_command_requires_optional_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def capture(
        command: list[str], root: Path = reproduce.ROOT, *, cache_root: Path | None = None
    ) -> int:
        commands.append(command)
        return 0

    monkeypatch.setattr(
        sys,
        "argv",
        ["reproduce.py", "test", "--all-dependencies", "--work-dir", str(tmp_path / "checks")],
    )
    monkeypatch.setattr(reproduce, "execute", capture)
    assert reproduce.main() == 0
    assert "--require-optional" in commands[0]
