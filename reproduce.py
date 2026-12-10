"""Submission entrypoint: offline replay, input checks and explicit paper tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any

# Keep read-only commands from creating files before child dispatch.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code/scripts"))
from project_runtime import cache_root_from_arguments  # noqa: E402
from workflow_initialization import initialize_task, seal_directory  # noqa: E402


def member(root: Path, relative: str) -> Path:
    """Resolve a declared member, rejecting traversal and escaping links."""
    value = PurePosixPath(relative)
    if value.is_absolute() or ".." in value.parts or ":" in relative or "\\" in relative:
        raise ValueError("A project-relative POSIX path is required.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("The declared file escapes its selected root.")
    return path


def load_tasks(root: Path = ROOT) -> dict[str, Any]:
    """Load the explicit paper-task registry; no script is imported or executed."""
    value = json.loads((root / "code/configs/reproduction_tasks.json").read_text(encoding="utf-8"))
    for task in value["tasks"].values():
        path = member(root, task["entrypoint"])
        if not path.is_file() or path.suffix != ".py":
            raise FileNotFoundError("A declared paper entrypoint is missing.")
    return value["tasks"]


def check_data(root: Path, data_root: Path, verify_hashes: bool) -> dict[str, Any]:
    """Check declared local inputs without downloading, opening arrays or modifying data."""
    manifest = json.loads((root / "code/configs/data_sources.json").read_text(encoding="utf-8"))
    records = []
    for item in manifest["files"]:
        path = member(data_root, item["path"])
        status = "PASS"
        if not path.is_file():
            status = "MISSING"
        elif path.stat().st_size != item["bytes"]:
            status = "SIZE_MISMATCH"
        elif verify_hashes:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != item["sha256"]:
                status = "HASH_MISMATCH"
        records.append({"path": item["path"], "family": item["family"], "status": status})
    return {
        "status": "PASS" if all(r["status"] == "PASS" for r in records) else "FAIL",
        "verification": "sha256" if verify_hashes else "existence_and_size",
        "files_checked": len(records),
        "files": records,
    }


def task_command(root: Path, task: dict[str, Any], python: str, arguments: list[str]) -> list[str]:
    """Build an argument-vector command; never invoke a shell or select another environment."""
    path = member(root, task["entrypoint"])
    prefix = task.get("argument_prefix", [])
    if not isinstance(prefix, list) or not all(isinstance(item, str) for item in prefix):
        raise ValueError("Task argument_prefix must be a list of strings.")
    if task.get("adapter") == "frozen":
        if prefix:
            raise ValueError("Frozen tasks declare script arguments in their stage recipe.")
        relative = path.relative_to(root / "code/scripts/frozen").as_posix()
        return [
            python,
            "-B",
            str(root / "code/scripts/frozen_runtime.py"),
            "--task",
            relative,
            *arguments,
        ]
    return [python, "-B", str(path), *prefix, *arguments]


def execute(command: list[str], root: Path = ROOT, *, cache_root: Path | None = None) -> int:
    """Run an explicitly selected local task with candidate-only import paths."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root / "code/src"), str(root / "code/scripts"), str(root)]
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    selected_cache = cache_root or cache_root_from_arguments(command, root)
    if selected_cache is not None:
        environment.setdefault("PAPER2_CACHE_ROOT", str(selected_cache.resolve()))
    return subprocess.run(command, cwd=root, env=environment, check=False).returncode


def main() -> int:
    """Provide small verified entry commands and expose the remaining paper workflows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="Explicit task interpreter")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the paper workflows without executing them")
    show = commands.add_parser("show", help="Show one workflow and its prerequisites")
    show.add_argument("task")
    demo = commands.add_parser("demo", help="Replay the bundled saved-result example; no fitting")
    demo.add_argument("--output", type=Path, default=ROOT / "results/offline_replay")
    data = commands.add_parser("check-data", help="Check already available public inputs offline")
    data.add_argument("--data-root", type=Path, default=ROOT)
    data.add_argument("--sha256", action="store_true")
    test = commands.add_parser("test", help="Run the distributed numerical and interface tests")
    test.add_argument("--work-dir", type=Path, default=ROOT / ".local/test_run")
    test.add_argument(
        "--all-dependencies",
        action="store_true",
        help="Require optional baseline dependencies; missing packages are errors",
    )
    commands.add_parser("check-package", help="Check distribution scope and known privacy patterns")
    initialize = commands.add_parser("init", help="Initialize one unused public run; no fitting")
    initialize.add_argument("task")
    initialize.add_argument("--output-root", type=Path, default=ROOT)
    seal = commands.add_parser("seal", help="Seal actual files; not a scientific validation")
    seal.add_argument("task")
    seal.add_argument("--output-root", type=Path, default=ROOT)
    seal.add_argument("--extend", action="store_true")
    stage = commands.add_parser("run-stage", help="Execute one named scientific workflow stage")
    stage.add_argument("task")
    stage.add_argument("stage")
    stage.add_argument("--output-root", type=Path, default=ROOT)
    stage.add_argument("--resource-root", type=Path)
    stage.add_argument("--provider-root", type=Path)
    stage.add_argument("--describe", action="store_true")
    run = commands.add_parser("run", help="Run an explicit workflow with its documented arguments")
    run.add_argument("task")
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "check-package":
        return execute([args.python, "-B", str(ROOT / "code/scripts/check_public_source.py")])
    if args.command == "check-data":
        result = check_data(ROOT, args.data_root.resolve(), args.sha256)
        print(json.dumps(result, indent=2))
        return int(result["status"] != "PASS")
    if args.command == "demo":
        output = args.output.resolve()
        if output.exists():
            raise FileExistsError("Choose an unused replay output directory.")
        return execute(
            [
                args.python,
                "-I",
                "-B",
                str(ROOT / "examples/offline_replay/verify_s10_minimal.py"),
                "--output",
                str(output),
            ]
        )
    if args.command == "test":
        work = args.work_dir.resolve()
        if work.exists():
            raise FileExistsError("Choose an unused test work directory.")
        work.mkdir(parents=True)
        arguments = ["--require-optional"] if args.all_dependencies else []
        return execute(
            [
                args.python,
                "-B",
                "-m",
                "pytest",
                "code/tests",
                "-q",
                "-o",
                "cache_dir=" + str(work / "cache"),
                "--basetemp=" + str(work / "tmp"),
                *arguments,
            ],
            cache_root=work / "runtime",
        )
    tasks = load_tasks()
    if args.command == "list":
        print("\n".join(f"{name:34s} {task['description']}" for name, task in tasks.items()))
        return 0
    if args.task not in tasks:
        parser.error("Unknown task; use 'list' to see the declared workflows.")
    if args.command == "init":
        output = initialize_task(ROOT, args.task, args.output_root)
        print(json.dumps({"status": "initialized_no_fit", "output": str(output)}))
        return 0
    if args.command in {"seal", "run-stage"}:
        task = tasks[args.task]
        output_root = args.output_root.resolve()
        if task.get("adapter") != "frozen" and output_root != ROOT:
            raise ValueError("Direct workflows require an isolated package as their output root.")
        output = member(output_root, task["run_directory"])
        if args.command == "seal":
            result = seal_directory(output, args.extend)
            print(json.dumps({"status": "byte_identity_sealed", "files": len(result)}))
            return 0
        stages = {item["name"]: item for item in task.get("stages", [])}
        if args.stage not in stages:
            parser.error("Unknown stage; inspect this task with show.")
        selected = stages[args.stage]
        if selected.get("operation") == "seal":
            if args.describe:
                print(
                    json.dumps(
                        {"operation": "seal", "output": str(output), "execution": "not_started"}
                    )
                )
            else:
                seal_directory(output)
            return 0
        selected_task = dict(task)
        selected_task.update(
            {key: selected[key] for key in ("entrypoint", "adapter") if key in selected}
        )
        arguments = [item.replace("{run_directory}", str(output)) for item in selected["arguments"]]
        if selected_task.get("adapter") == "frozen":
            prefix = ["--output-root", str(output_root)]
            if args.resource_root is not None:
                prefix += ["--resource-root", str(args.resource_root.resolve())]
            if args.provider_root is not None:
                prefix += ["--provider-root", str(args.provider_root.resolve())]
            arguments = [*prefix, "--", *arguments]
        else:
            if args.provider_root is not None:
                raise ValueError("Pass direct provider input arguments through run.")
            if args.resource_root is not None:
                flag = selected_task.get("resource_root_argument")
                if flag != "--resource-root":
                    raise ValueError(
                        "Pass explicit input arguments through run for this direct workflow."
                    )
                arguments.extend([flag, str(args.resource_root.resolve())])
        command = task_command(ROOT, selected_task, args.python, arguments)
        if args.describe:
            print(json.dumps({"command": command, "execution": "not_started"}, indent=2))
            return 0
        if not (output / "run_metadata.json").is_file():
            raise FileNotFoundError("Initialize this task first with reproduce.py init.")
        return execute(command)
    if args.command == "show":
        print(json.dumps(tasks[args.task], indent=2))
        return 0
    arguments = args.arguments
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    return execute(task_command(ROOT, tasks[args.task], args.python, arguments))


if __name__ == "__main__":
    raise SystemExit(main())
