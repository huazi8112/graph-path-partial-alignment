"""Public run initialization and byte seals; neither operation certifies scientific results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

from project_runtime import write_artifact_metadata

SEAL_NAMES = {"sha256_manifest.json", "SHA256_manifest.txt", "SHA256SUMS.txt"}
PLAN_NAMES = (
    "protocol.md",
    "preexecution_review.md",
    "prospective_protocol.md",
    "roi_prospective_protocol.md",
    "component_followup_protocol.md",
    "experimental_preregistration_v1.md",
    "baseline_matrix_v1.md",
    "theorem_experiment_mapping.md",
    "experiment_stop_rules.md",
)


def digest(path: Path) -> str:
    """Hash a local file without loading a full scientific array into memory."""
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def local_member(root: Path, relative: str) -> Path:
    """Require a portable relative path and reject traversal or escaping links."""
    logical = PurePosixPath(relative)
    if logical.is_absolute() or ".." in logical.parts or ":" in relative or "\\" in relative:
        raise ValueError("Expected a project-relative POSIX path.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("A workflow member escapes its selected root.")
    return path


def registry(package: Path) -> dict[str, Any]:
    """Read the public workflow registry without importing experiment producers."""
    return dict(
        json.loads((package / "code/configs/reproduction_tasks.json").read_text("utf-8"))["tasks"]
    )


def initialize_task(package: Path, name: str, output_root: Path | None = None) -> Path:
    """Create one unused declared run with current metadata and a public execution plan.

    This creates no historical approval, independent review or preregistration.
    Scientific configurations retain their values; no fitting/scoring is launched.
    Direct legacy entrypoints operate in the selected package, so their root cannot
    be silently redirected. Frozen entrypoints support an explicit output root.
    """
    package = package.resolve()
    task = registry(package)[name]
    relative = task.get("run_directory")
    if relative is None:
        raise ValueError("This task allocates its own output or requires explicit input arguments.")
    output = package if output_root is None else output_root.resolve()
    if task.get("adapter") != "frozen" and output != package:
        raise ValueError(
            "Direct tasks require an isolated package root; external output unsupported."
        )
    target = local_member(output, relative)
    if not target.is_relative_to(output / "runs"):
        raise ValueError("A declared run must stay below runs/.")
    # Check source/config inputs before creating the output directory.
    inputs = [task["entrypoint"], "code/configs/reproduction_tasks.json"]
    inputs.extend(task.get("configurations", []))
    inputs.extend(stage["entrypoint"] for stage in task.get("stages", []) if "entrypoint" in stage)
    hashes = {key: digest(local_member(package, key)) for key in inputs}
    configs = {
        key: json.loads(local_member(package, key).read_text("utf-8"))
        for key in task.get("configurations", [])
    }
    target.mkdir(parents=True, exist_ok=False)
    write_artifact_metadata(output, target)
    specification = {
        "task": name,
        "execution_status": "initialized_no_fit",
        "review_status": "not_performed_by_initializer",
        "historical_preregistration_claimed": False,
        "current_source_and_config_sha256": hashes,
        "configurations": configs,
        "stages": task.get("stages", []),
        "prerequisites": task.get("prerequisites", []),
    }
    (target / "initialization.json").write_text(
        json.dumps(specification, indent=2) + "\n", encoding="utf-8"
    )
    plan = (
        "# Public execution specification\n\n"
        "This document describes a new local reproduction run. It is not a historical "
        "review, approval or preregistration. Legacy protocol/review filenames refer to "
        "this explicit current execution plan. No independent review is asserted.\n\n"
        "Preserve sample/order identities, objective definitions, random seeds, precision, "
        "stopping criteria and all failed results. Fit before opening scoring-only "
        "references where required by the selected producer. Do not tune to an archived score.\n\n"
        "```json\n" + json.dumps(specification, indent=2) + "\n```\n"
    )
    for filename in PLAN_NAMES:
        (target / filename).write_text(plan, encoding="utf-8")
    return target


def seal_directory(directory: Path, extend: bool = False) -> dict[str, str]:
    """Seal actual output bytes, independently of convergence or scientific validation.

    New seals never overwrite old ones. Explicit extension first verifies every
    existing member and can add newly produced files. Logs and caches are excluded
    because downstream stages may append to them; their existence is not evidence
    of success. All symlinks and paths outside the selected run are rejected.
    """
    directory = directory.resolve(strict=True)
    old_path = directory / "sha256_manifest.json"
    present = [directory / name for name in SEAL_NAMES if (directory / name).exists()]
    if present and not extend:
        raise FileExistsError("A seal already exists; use explicit --extend after a new stage.")
    if present and not old_path.is_file():
        raise ValueError("Cannot extend a partial seal without its JSON identity record.")
    previous = json.loads(old_path.read_text("utf-8")) if old_path.exists() else {}
    for relative, expected in previous.items():
        if digest(local_member(directory, relative)) != expected:
            raise ValueError(f"A previously sealed member changed: {relative}")
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise ValueError("Run seals cannot include escaping links.")
        if not path.is_file() or (path.parent == directory and path.name in SEAL_NAMES):
            continue
        relative = path.relative_to(directory)
        if path.suffix == ".log" or any(
            part in {".local", "__pycache__", ".pytest_cache"} for part in relative.parts
        ):
            continue
        result[relative.as_posix()] = digest(path)
    text = "".join(f"{value}  {key}\n" for key, value in sorted(result.items()))
    payloads = {
        "sha256_manifest.json": json.dumps(result, indent=2) + "\n",
        "SHA256_manifest.txt": text,
        "SHA256SUMS.txt": text,
    }
    for filename, payload in payloads.items():
        # A checked extension replaces only these derived index files.
        mode = "w" if extend else "x"
        with (directory / filename).open(mode, encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    return result


def verify_provider_inputs(package: Path, resources: Path) -> dict[str, str]:
    """Validate all declared provider bytes for the cross-platform technical screen."""
    record = json.loads((package / "code/configs/data_sources.json").read_text("utf-8"))
    result = {}
    for item in record["files"]:
        path = local_member(resources, item["path"])
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"Provider input identity mismatch: {item['path']}")
        result[item["path"]] = item["sha256"]
    return result
