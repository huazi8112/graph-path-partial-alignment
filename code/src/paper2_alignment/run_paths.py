"""Resolve explicitly migrated local run paths without rewriting archived evidence."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any


def migration_record(root: Path) -> dict[str, Any]:
    """Read the local relocation record; absence means no migrated paths."""
    group = root / "code" if (root / "code").is_dir() else root
    path = group / "configs" / "run_path_migration.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"paths": {}}


def resolve_project_path(root: Path, value: str | Path) -> Path:
    """Resolve old or current project paths, rejecting traversal and escaping links."""
    root = root.resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path escapes the selected project.")
    relative = path.relative_to(root).as_posix()
    pairs = migration_record(root).get("paths", {})
    for old, new in sorted(pairs.items(), key=lambda item: len(item[0]), reverse=True):
        if relative == old or relative.startswith(old + "/"):
            path = (root / (new + relative[len(old) :])).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Migration target escapes the selected project.")
            break
    return path


def source_matches(root: Path, relative: str, expected: str, archive: Path) -> bool:
    """Check exact source identity or the explicitly reviewed path-only reader edit.

    Only run_e03b.py may use the recorded before/after pair. Its original ZIP
    member must also match. Objective, solver and mechanism modules remain exact.
    """
    current = hashlib.sha256(resolve_project_path(root, relative).read_bytes()).hexdigest()
    if current == expected:
        return True
    logical = relative.removeprefix("code/")
    if logical != "scripts/run_e03b.py":
        return False
    entry = migration_record(root).get("source_compatibility", {}).get(logical, {})
    approved_before = entry.get("compatible_before_sha256", [entry.get("before_sha256")])
    if expected not in approved_before or entry.get("after_sha256") != current:
        return False
    try:
        with zipfile.ZipFile(archive) as stream:
            return hashlib.sha256(stream.read(relative)).hexdigest() == expected
    except (OSError, KeyError, zipfile.BadZipFile):
        return False


def layout_source_matches(root: Path, relative: str, expected: str) -> bool:
    """Accept exact source bytes or an explicitly archived path-only compatibility edit."""
    current = hashlib.sha256(resolve_project_path(root, relative).read_bytes()).hexdigest()
    if current == expected:
        return True
    entry = migration_record(root).get("layout_source_compatibility", {}).get(relative)
    if not entry or entry.get("before_sha256") != expected or entry.get("after_sha256") != current:
        return False
    original = resolve_project_path(root, entry["original"])
    return original.is_file() and hashlib.sha256(original.read_bytes()).hexdigest() == expected
