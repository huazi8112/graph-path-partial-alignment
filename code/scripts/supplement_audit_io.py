"""Bounded, read-only inputs and exclusive outputs for saved-result audits."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from project_runtime import project_root
from public_input_provenance import checked_path, file_sha256

PACKAGE = project_root()


def read_json(path: Path) -> Any:
    """Read a local UTF-8 scientific record without coercing its fields."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: Path, value: Any) -> None:
    """Write finite JSON once; an existing artifact is never replaced."""
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Export nonempty scientific rows once, preserving column insertion order."""
    if not rows:
        raise ValueError("No scientific rows were produced.")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class SealedResources:
    """Verify each consumed member against its declared run seal before opening it.

    The resource root supplies derived inputs only. Provider images are verified
    separately against data_sources.json. A seal identifies bytes, not convergence
    or scientific validity. Traversal and escaping symbolic links are rejected.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.hashes: dict[str, str] = {}
        self._seals: dict[tuple[str, str], dict[str, str]] = {}

    def bind(self, relative: str, expected: str) -> Path:
        """Return one root-confined file only if its exact bytes match the seal."""
        path = checked_path(self.root, relative)
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError("Sealed scientific input differs: " + relative)
        self.hashes[relative] = actual
        return path

    def member(self, run: str, name: str, seal: str = "sha256_manifest.json") -> Path:
        """Read JSON or conventional SHA256 text seals with run- or root-relative keys."""
        key = (run, seal)
        if key not in self._seals:
            path = checked_path(self.root, run + "/" + seal)
            if path.suffix == ".json":
                values = read_json(path)
            else:
                values = {
                    line.split(maxsplit=1)[1].strip(): line.split(maxsplit=1)[0]
                    for line in path.read_text("utf-8-sig").splitlines()
                    if line.strip()
                }
            if not isinstance(values, dict) or not values:
                raise ValueError("Expected a nonempty scientific byte seal.")
            self._seals[key] = values
            self.hashes[run + "/" + seal] = file_sha256(path)
        expected = self._seals[key].get(name) or self._seals[key].get(run + "/" + name)
        if not isinstance(expected, str):
            raise ValueError("Scientific input is absent from seal: " + run + "/" + name)
        return self.bind(run + "/" + name, expected)


def new_output(output: Path) -> Path:
    """Create a new explicit output directory, failing closed on existing paths."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def finish(output: Path, inputs: SealedResources, script: Path, status: dict[str, Any]) -> None:
    """Record actual consumed bytes/current sources and seal new outputs without self-cycles."""
    save_json(output / "input_hashes.json", inputs.hashes)
    save_json(
        output / "execution.json",
        {
            "optimization_performed": False,
            "current_entrypoint": script.relative_to(PACKAGE).as_posix(),
            "current_entrypoint_sha256": file_sha256(script),
            **status,
        },
    )
    save_json(
        output / "sha256_manifest.json",
        {
            path.relative_to(output).as_posix(): file_sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "sha256_manifest.json"
        },
    )
