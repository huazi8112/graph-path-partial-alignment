"""Local identity checks and output helpers for saved-result supplement readouts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    """Hash an explicitly selected file without changing it."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def member(root: Path, relative: str) -> Path:
    """Resolve a project-relative scientific input; reject traversal and escaping links."""
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("A relative input inside the selected resource root is required.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("The selected input escapes its resource root.")
    return path


def read_json(path: Path) -> Any:
    """Read one explicit scientific metadata file."""
    return json.loads(path.read_text(encoding="utf-8"))


def bound_files(root: Path, directory: str, names: Iterable[str]) -> dict[str, str]:
    """Verify selected numerical artifacts against their existing run seal.

    JSON seals and the older two-column SHA256SUMS representation bind the same
    scientific bytes. Unselected history, review records, manuscripts and source
    archives are not execution prerequisites. A missing seal/member or changed
    selected byte fails before scoring; no identity is regenerated here.
    """
    folder = member(root, directory)
    json_seal = folder / "sha256_manifest.json"
    if json_seal.is_file():
        expected = read_json(json_seal)
        if "files" in expected and isinstance(expected["files"], dict):
            expected = expected["files"]
    else:
        text_seal = folder / "SHA256SUMS.txt"
        if not text_seal.is_file():
            raise FileNotFoundError("A scientific input seal is required: " + directory)
        expected = {}
        for line in text_seal.read_text("utf-8").splitlines():
            if line.strip():
                value, name = line.split(maxsplit=1)
                expected[name.removeprefix("*").removeprefix("./")] = value
    checked = {}
    for name in names:
        path = member(folder, name)
        if name not in expected or digest(path) != expected[name]:
            raise ValueError("Sealed scientific input changed: " + directory + "/" + name)
        checked[path.relative_to(root.resolve()).as_posix()] = expected[name]
    return checked


def write_rows(path: Path, rows: list[dict[str, Any]], *, newline: str = "\r\n") -> None:
    """Write full-precision CSV rows, retaining empty/undefined cells and field order."""
    if not rows:
        raise ValueError("A table must retain at least one explicitly defined row.")
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=list(keys), lineterminator=newline)
        table.writeheader()
        table.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    """Write fresh finite JSON; never overwrite an earlier analysis or failure."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def record_inputs(output: Path, checked: dict[str, str], protocol: dict[str, Any]) -> None:
    """Record actual numerical inputs and present scientific rules, without review claims."""
    write_json(output / "input_sha256.json", checked)
    write_json(
        output / "environment.json",
        {
            "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
            "execution": "saved-result postprocessing; no dependency installation or fitting",
        },
    )
    write_json(
        output / "scientific_protocol.json",
        {
            **protocol,
            "new_fits": 0,
            "historical_review_claimed": False,
            "input_role": "sealed numerical artifacts; saved statistics are not calculation inputs",
        },
    )
