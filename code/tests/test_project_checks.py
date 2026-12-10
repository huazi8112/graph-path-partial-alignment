from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import check_project
from check_project import (
    TypeCheckGroup,
    inspect_contracts,
    partition_sources,
    run_check,
    run_source_check,
    run_type_groups,
    split_source_commands,
    typecheck_groups,
)
from project_runtime import sha256


def test_legacy_deferral_expires_when_source_changes(tmp_path: Path) -> None:
    source = tmp_path / "src" / "legacy.py"
    source.parent.mkdir()
    source.write_text("def legacy():\n    return 1\n", encoding="utf-8")
    baseline = {"src/legacy.py": sha256(source)}
    active, legacy = partition_sources(tmp_path, baseline)
    assert active == [] and legacy == [source]
    source.write_text("def legacy():\n    return 2\n", encoding="utf-8")
    active, legacy = partition_sources(tmp_path, baseline)
    assert active == [source] and legacy == []


def test_interface_gate_rejects_untyped_and_dynamic_execution(tmp_path: Path) -> None:
    source = tmp_path / "example.py"
    source.write_text("def calculate(value):\n    return eval(value)\n", encoding="utf-8")
    findings = inspect_contracts([source], tmp_path)
    assert any("untyped public interface" in finding for finding in findings)
    assert any("dynamic execution" in finding for finding in findings)


def test_nonzero_tool_exit_is_not_reported_as_pass(tmp_path: Path) -> None:
    result = run_check(
        [sys.executable, "-B", "-c", "raise SystemExit(3)"], tmp_path, tmp_path, "expected_failure"
    )
    assert result["status"] == "FAIL" and result["returncode"] == 3
    assert (tmp_path / "expected_failure.log").exists()


def test_utf8_tool_output_survives_windows_default_encoding(tmp_path: Path) -> None:
    command = [sys.executable, "-B", "-X", "utf8", "-c", "print(chr(0x65e5)+chr(0x5fd7))"]
    result = run_check(command, tmp_path, tmp_path, "unicode_output")
    assert result["status"] == "PASS"
    assert (tmp_path / "unicode_output.log").read_text(encoding="utf-8").strip() == "日志"


def test_checker_supplies_eof_instead_of_waiting_for_stdin(tmp_path: Path) -> None:
    """非交互工具读stdin时应立即获得EOF，不能无限等待。"""
    result = run_check(
        [sys.executable, "-B", "-c", "import sys; print(len(sys.stdin.read()))"],
        tmp_path,
        tmp_path,
        "stdin_eof",
        timeout_seconds=5,
    )
    assert result["status"] == "PASS"
    assert (tmp_path / "stdin_eof.log").read_text(encoding="utf-8").strip() == "0"


def test_timeout_is_a_failure_and_retains_partial_output(tmp_path: Path) -> None:
    """超时保留输出并记FAIL，不能把结束进程当作检查通过。"""
    command = [sys.executable, "-B", "-c", "import time; print('began', flush=True); time.sleep(5)"]
    result = run_check(command, tmp_path, tmp_path, "timed_out", timeout_seconds=1)
    assert result["status"] == "FAIL" and result["reason"] == "TimeoutExpired"
    assert "began" in (tmp_path / "timed_out.log").read_text(encoding="utf-8")


def test_windows_command_budget_preserves_every_quoted_unicode_path() -> None:
    prefix = [sys.executable, "-m", "black", "--check"]
    targets = [f"code/a directory/astral_\U0001f600_{i:04d}.py" for i in range(1024)]
    commands = split_source_commands(prefix, targets)
    assert len(commands) > 1
    assert [path for batch in commands for path in batch[len(prefix) :]] == targets
    assert all(
        len(subprocess.list2cmdline(batch).encode("utf-16-le")) // 2 + 1 <= 30000
        for batch in commands
    )
    with pytest.raises(ValueError, match="One source path"):
        split_source_commands(prefix, ["x" * 30001])


def test_batched_failure_does_not_hide_or_skip_later_sources(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-B",
        "-c",
        "import sys; print(sys.argv[1]); sys.exit(3 if sys.argv[1]=='bad' else 0)",
    ]
    limit = len(subprocess.list2cmdline(command + ["good"]).encode("utf-16-le")) // 2 + 1
    result = run_source_check(
        command, ["bad", "good"], tmp_path, tmp_path, "batch", max_units=limit
    )
    assert result["status"] == "FAIL" and result["source_count"] == 2
    assert [item["returncode"] for item in result["batches"]] == [3, 0]
    assert "good" in (tmp_path / "batch_002.log").read_text(encoding="utf-8")


def test_response_file_keeps_one_complete_target_set(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        "-c",
        "import argparse; p=argparse.ArgumentParser(fromfile_prefix_chars='@'); "
        "p.add_argument('paths',nargs='+'); print(repr(p.parse_args().paths))",
    ]
    targets = ["code/space in name.py", "code/另一个.py"]
    result = run_source_check(command, targets, tmp_path, tmp_path, "response", response_file=True)
    assert result["status"] == "PASS"
    assert (tmp_path / "response.log").read_text(encoding="utf-8").strip() == repr(targets)


def test_owned_sources_exclude_upstream_and_include_public_root(tmp_path: Path) -> None:
    names = [
        "code/src/third_party/vendor/unchanged.py",
        "code/src/implementation/third_party_helpers.py",
        "code/scripts/worker.py",
        "reproduce.py",
    ]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n", encoding="utf-8")
    active, legacy = partition_sources(tmp_path, {})
    assert {path.relative_to(tmp_path).as_posix() for path in active} == set(names[1:])
    assert not legacy


def test_frozen_duplicate_names_get_independent_import_graphs(tmp_path: Path) -> None:
    contents = {
        "code/scripts/worker.py": "value = 1\n",
        "code/scripts/frozen/first/worker.py": "import worker\nfrom helper import value\n",
        "code/scripts/frozen/second/helper.py": "value = 2\n",
        "code/scripts/frozen/unrelated/worker.py": "value = 3\n",
        "reproduce.py": "value = 4\n",
    }
    for name, content in contents.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    paths, _ = partition_sources(tmp_path, {})
    groups = typecheck_groups(paths, tmp_path)
    actual = {group.name: group for group in groups}
    assert set(actual) == {"main", "frozen_first", "frozen_second", "frozen_unrelated"}
    assert set(actual["main"].targets) == {"code/scripts/worker.py", "reproduce.py"}
    assert actual["frozen_first"].import_paths[:2] == (
        "code/scripts/frozen/first",
        "code/scripts/frozen/second",
    )
    assert "code/scripts/frozen/unrelated" not in actual["frozen_first"].import_paths
    targets = [path for group in groups for path in group.targets]
    assert len(targets) == len(set(targets)) == len(contents)
    assert set(targets) == set(contents)


def test_type_group_failure_does_not_skip_later_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = []

    def checker(
        command: list[str],
        targets: list[str],
        root: Path,
        output: Path,
        name: str,
        **options: Any,
    ) -> dict[str, Any]:
        called.append((name, targets, options))
        return {"status": "FAIL" if name == "mypy_main" else "PASS"}

    monkeypatch.setattr(check_project, "run_source_check", checker)
    groups = [
        TypeCheckGroup("main", ("reproduce.py",), ("code/src", "code/scripts")),
        TypeCheckGroup("frozen_first", ("code/scripts/frozen/first/worker.py",), ("first",)),
    ]
    record = run_type_groups(["python", "-m", "mypy"], groups, tmp_path, tmp_path)
    assert record["status"] == "FAIL" and record["source_count"] == 2
    assert [name for name, _, _ in called] == ["mypy_main", "mypy_frozen_first"]
    assert all(options["response_file"] for _, _, options in called)
    assert called[-1][2]["environment"] == {"MYPYPATH": "first"}
