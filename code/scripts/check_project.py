"""无安装、无自动修复的本地代码门禁；旧文件按固定哈希渐进接入。"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from project_runtime import code_root, new_artifact_directory, prepare_runtime, project_root, sha256


def partition_sources(root: Path, baseline: dict[str, str]) -> tuple[list[Path], list[Path]]:
    """Check owned code; preserve existing byte-bound legacy deferrals.

    Bundled upstream sources have their own license and fixed-byte integrity
    checks. They are excluded explicitly, without creating legacy exemptions.
    The public root entrypoint is owned code and belongs to the same gate.
    """
    active: list[Path] = []
    legacy: list[Path] = []
    upstream = code_root(root) / "src" / "third_party"
    sources = []
    for directory in ["src", "scripts", "tests"]:
        for path in sorted((code_root(root) / directory).rglob("*.py")):
            if not path.is_relative_to(upstream):
                sources.append(path)
    if (root / "reproduce.py").is_file():
        sources.append(root / "reproduce.py")
    for path in sources:
        relative = path.relative_to(root).as_posix()
        unchanged = baseline.get(relative) == sha256(path)
        (legacy if unchanged else active).append(path)
    return active, legacy


@dataclass(frozen=True)
class TypeCheckGroup:
    """One mypy import graph, with explicit package-relative search paths."""

    name: str
    targets: tuple[str, ...]
    import_paths: tuple[str, ...]


def typecheck_groups(paths: list[Path], root: Path) -> list[TypeCheckGroup]:
    """Separate ordinary modules from independent historical source groups.

    A frozen group can import another frozen group by module name. Only those
    static dependencies are added to its search path; unrelated same-name
    historical modules cannot accidentally win import resolution.
    """
    frozen = code_root(root) / "scripts" / "frozen"
    grouped: dict[str, list[Path]] = {}
    for path in paths:
        group = path.relative_to(frozen).parts[0] if path.is_relative_to(frozen) else "main"
        grouped.setdefault(group, []).append(path)
    frozen_groups = {key: value for key, value in grouped.items() if key != "main"}
    owners: dict[str, set[str]] = {}
    for group, sources in frozen_groups.items():
        for path in sources:
            owners.setdefault(path.stem, set()).add(group)
    dependencies: dict[str, set[str]] = {name: set() for name in frozen_groups}
    for group, sources in frozen_groups.items():
        for path in sources:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [item.name.split(".")[0] for item in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    names = [node.module.split(".")[0]]
                for name in names:
                    candidates = owners.get(name, set())
                    if group in candidates:
                        continue  # Same-group siblings take precedence.
                    if len(candidates) > 1:
                        raise ValueError(f"Ambiguous frozen import {name!r} in group {group!r}")
                    dependencies[group].update(candidates)
    result = []
    common = tuple(
        (code_root(root) / directory).relative_to(root).as_posix()
        for directory in ("src", "scripts")
    )
    for group in sorted(grouped, key=lambda value: (value != "main", value)):
        search = []
        if group != "main":
            pending = [group]
            seen = set()
            while pending:
                dependency = pending.pop(0)
                if dependency in seen:
                    continue
                seen.add(dependency)
                search.append((frozen / dependency).relative_to(root).as_posix())
                pending.extend(sorted(dependencies[dependency] - seen))
        result.append(
            TypeCheckGroup(
                "main" if group == "main" else "frozen_" + group,
                tuple(path.relative_to(root).as_posix() for path in grouped[group]),
                tuple(search) + common,
            )
        )
    return result


def inspect_contracts(paths: list[Path], root: Path) -> list[str]:
    """检查公开接口注解与明确禁止的动态执行；不推断数学正确性。"""
    findings = []
    for path in paths:
        content = path.read_text(encoding="utf-8-sig")
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(content, filename=relative)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                if node.args.vararg:
                    args.append(node.args.vararg)
                if node.args.kwarg:
                    args.append(node.args.kwarg)
                missing = [
                    arg.arg
                    for arg in args
                    if arg.arg not in {"self", "cls"} and arg.annotation is None
                ]
                if missing or node.returns is None:
                    findings.append(
                        f"{relative}:{node.lineno}: untyped public interface {node.name}"
                    )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"eval", "exec"}:
                    findings.append(f"{relative}:{node.lineno}: dynamic execution is prohibited")
        private_pattern = r"(?i)(C:\\Users\\|ghp_[A-Za-z0-9]{20,})"
        if re.search(private_pattern, content):
            findings.append(f"{relative}: private path/token pattern; review locally")
    return findings


def run_check(
    command: list[str],
    root: Path,
    output: Path,
    name: str,
    *,
    timeout_seconds: float = 120,
    environment: dict[str, str] | None = None,
) -> dict[str, Any]:
    """保存完整本地输出，按实际退出码记录结果；不把缺工具当通过。"""
    try:
        result = subprocess.run(
            command,
            cwd=root,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=timeout_seconds,
            env={**os.environ, **environment} if environment is not None else None,
        )
    except subprocess.TimeoutExpired as error:
        pieces = []
        for value in (error.stdout, error.stderr):
            if value is not None:
                pieces.append(
                    value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
                )
        (output / (name + ".log")).write_text(
            "TimeoutExpired after " + str(timeout_seconds) + " seconds\n" + "".join(pieces),
            encoding="utf-8",
        )
        return {
            "check": name,
            "status": "FAIL",
            "reason": "TimeoutExpired",
            "timeout_seconds": timeout_seconds,
            "evidence": name + ".log",
        }
    except (OSError, UnicodeError) as error:
        (output / (name + ".log")).write_text(
            type(error).__name__ + ": " + str(error), encoding="utf-8"
        )
        return {
            "check": name,
            "status": "FAIL",
            "reason": type(error).__name__,
            "evidence": name + ".log",
        }
    (output / (name + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
    return {
        "check": name,
        "status": "PASS" if result.returncode == 0 else "FAIL",
        "returncode": result.returncode,
        "command": ["<selected-python>"] + command[1:],
        "evidence": name + ".log",
    }


def split_source_commands(
    command: list[str], targets: list[str], *, max_units: int = 30000
) -> list[list[str]]:
    """Bound quoted Windows command lines, including UTF-16 units and the NUL.

    Keep every target exactly once and in order. An individually oversized path
    is an error, never a reason to silently omit that source from the gate.
    """

    def units(arguments: list[str]) -> int:
        return len(subprocess.list2cmdline(arguments).encode("utf-16-le")) // 2 + 1

    if units(command) > max_units:
        raise ValueError("Checker command prefix exceeds the command-line limit")
    batches: list[list[str]] = []
    current = command.copy()
    for target in targets:
        if units(command + [target]) > max_units:
            raise ValueError("One source path exceeds the command-line limit")
        if units(current + [target]) > max_units:
            batches.append(current)
            current = command.copy()
        current.append(target)
    if len(current) > len(command):
        batches.append(current)
    return batches


def run_source_check(
    command: list[str],
    targets: list[str],
    root: Path,
    output: Path,
    name: str,
    *,
    response_file: bool = False,
    max_units: int = 30000,
    environment: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Check all sources without exceeding Windows' process-creation limit.

    Mypy supports @response files, so it checks the entire import graph in one
    invocation. File-local format/lint tools use size-bounded batches; all
    batches run even after a failure and retain their individual receipts.
    """
    if not targets:
        raise ValueError("A source check requires at least one target")
    if any("\n" in target or "\r" in target for target in targets):
        raise ValueError("Source paths must not contain line breaks")
    if response_file:
        arguments_path = output / (name + "_sources.txt")
        arguments_path.write_text("\n".join(targets) + "\n", encoding="utf-8")
        record = run_check(
            command + ["@" + str(arguments_path)], root, output, name, environment=environment
        )
        record.update(source_count=len(targets), invocation="response_file")
        return record
    commands = split_source_commands(command, targets, max_units=max_units)
    batches = [
        run_check(batch, root, output, f"{name}_{index:03d}", environment=environment)
        for index, batch in enumerate(commands, 1)
    ]
    return {
        "check": name,
        "status": "PASS" if all(item["status"] == "PASS" for item in batches) else "FAIL",
        "source_count": len(targets),
        "invocation": "bounded_batches",
        "batches": batches,
    }


def run_type_groups(
    command: list[str], groups: list[TypeCheckGroup], root: Path, output: Path
) -> dict[str, Any]:
    """Run every independent mypy graph and propagate any group's real failure."""
    records = []
    for group in groups:
        record = run_source_check(
            command,
            list(group.targets),
            root,
            output,
            "mypy_" + group.name,
            response_file=True,
            environment={"MYPYPATH": os.pathsep.join(group.import_paths)},
        )
        record["import_paths"] = list(group.import_paths)
        records.append(record)
    return {
        "check": "mypy",
        "status": "PASS" if all(record["status"] == "PASS" for record in records) else "FAIL",
        "source_count": sum(len(group.targets) for group in groups),
        "invocation": "independent_import_graphs",
        "groups": records,
    }


def main() -> int:
    """检查新/改代码，默认执行轻量测试，不运行科学实验。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tests", action="store_true", help="Explicit partial check only")
    parser.add_argument(
        "--output-root", type=Path, help="Write quality reports and caches under this work root"
    )
    args = parser.parse_args()
    root = project_root()
    output_root = root if args.output_root is None else args.output_root.resolve()
    if args.output_root is not None:
        os.environ.setdefault("PAPER2_CACHE_ROOT", str(output_root / ".local"))
    prepare_runtime(root)
    output = new_artifact_directory(output_root, "quality", "code_checks")
    baseline_path = code_root(root) / "configs" / "code_quality_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    active, legacy = partition_sources(root, baseline["unchanged_legacy_sources"])
    groups = typecheck_groups(active, root)
    records: list[dict[str, Any]] = []
    contracts = inspect_contracts(active, root)
    records.append(
        {
            "check": "public_contracts",
            "status": "FAIL" if contracts else "PASS",
            "findings": contracts,
        }
    )
    targets = [path.relative_to(root).as_posix() for path in active]
    tools = {
        "black": ["black", "--check", "--workers", "1"],
        # isort 5.13.2 creates a Pool even for jobs=1; zero selects its serial path.
        "isort": ["isort", "--check-only", "--diff", "--jobs", "0"],
        "flake8": ["flake8", "--jobs", "1"],
        # pyproject's relative cache_dir must not redirect this check into source.
        "mypy": ["mypy", "--cache-dir", os.environ["MYPY_CACHE_DIR"]],
    }
    versions = {}
    for name, arguments in tools.items():
        if importlib.util.find_spec(name) is None:
            records.append(
                {
                    "check": name,
                    "status": "FAIL",
                    "reason": "tool unavailable; no install attempted",
                }
            )
            continue
        versions[name] = importlib.metadata.version(name)
        if targets:
            command = [sys.executable, "-B", "-X", "utf8", "-m"] + arguments
            if name == "mypy":
                records.append(run_type_groups(command, groups, root, output))
                continue
            records.append(
                run_source_check(
                    command,
                    targets,
                    root,
                    output,
                    name,
                )
            )
    test_work = Path(os.environ["TEMP"]) / ("q" + sha256(output / "run_metadata.json")[:8])
    if args.skip_tests:
        records.append({"check": "tests", "status": "WARNING", "reason": "explicitly skipped"})
    else:
        test_command = (
            [
                sys.executable,
                "-B",
                str(root / "reproduce.py"),
                "test",
                "--work-dir",
                str(test_work),
            ]
            if (root / "reproduce.py").is_file()
            else [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                str(code_root(root) / "tests"),
                "-o",
                "cache_dir=" + str(test_work / "cache"),
                "--basetemp=" + str(test_work / "tmp"),
            ]
        )
        records.append(
            run_check(
                test_command,
                root,
                output,
                "tests",
            )
        )
    if legacy:
        records.append(
            {
                "check": "legacy_migration",
                "status": "WARNING",
                "reason": "Unchanged legacy sources not certified by new format/type gates",
                "files": [path.relative_to(root).as_posix() for path in legacy],
            }
        )
    statuses = [record["status"] for record in records]
    status = "FAIL" if "FAIL" in statuses else "WARNING" if "WARNING" in statuses else "PASS"
    report = {
        "status": status,
        "checks": records,
        "tool_versions": versions,
        "active_files": targets,
        "excluded_upstream_sources": [
            path.relative_to(root).as_posix()
            for path in sorted((code_root(root) / "src" / "third_party").rglob("*.py"))
        ],
        "upstream_policy": (
            "Bundled upstream code is excluded from owned-code style/type/interface gates. "
            "Its original byte identities and license require separate integrity checks."
        ),
        "baseline_sha256": sha256(baseline_path),
        "test_work_directory": (
            (
                test_work.relative_to(output_root).as_posix()
                if test_work.is_relative_to(output_root)
                else str(test_work)
            )
            if not args.skip_tests
            else None
        ),
        "test_work_directory_base": (
            "output_root" if test_work.is_relative_to(output_root) else "absolute"
        ),
        "scope": "Code checks/tests only; no scientific solve or clean-environment reproduction",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": status,
                "report": (output / "report.json").relative_to(output_root).as_posix(),
            }
        )
    )
    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
