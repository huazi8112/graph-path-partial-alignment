"""Public, offline input and adapted-source contracts without acquisition receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def checked_path(root: Path, relative: str) -> Path:
    """Resolve a declared relative resource, rejecting traversal and escaping links."""
    if Path(relative).is_absolute():
        raise ValueError("A public resource path must be relative.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Public resource escapes its selected root.")
    return path


def file_sha256(path: Path) -> str:
    """Hash exact bytes in bounded memory; never download or modify an input."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def provider_files(
    package: Path, resources: Path, family: str, relative_paths: list[str] | None = None
) -> list[dict[str, Any]]:
    """Verify declared family containers by both byte size and SHA-256.

    The selected resource root follows data_sources.json's relative layout. A
    successful check identifies provider bytes, not biological correspondence or
    redistribution permission. Missing or changed inputs raise before fitting.
    """
    manifest = json.loads((package / "code/configs/data_sources.json").read_text("utf-8"))
    records = [dict(row) for row in manifest["files"] if row["family"] == family]
    if relative_paths is not None:
        selected = set(relative_paths)
        records = [row for row in records if row["path"] in selected]
        if {row["path"] for row in records} != selected:
            raise ValueError("Requested provider paths are not declared for this family.")
    if not records:
        raise ValueError("No public inputs declared for family: " + family)
    for row in records:
        path = checked_path(resources, row["path"])
        if path.stat().st_size != row["bytes"] or file_sha256(path) != row["sha256"]:
            raise ValueError("Public input identity differs: " + row["path"])
    return records


def verify_source_contract(package: Path, group: str) -> dict[str, str]:
    """Check adapted sources against explicit current identities, preserving history.

    Historical identities are descriptive evidence in a separate field; they
    never authorize arbitrary changed sources. The public contract excludes
    itself to avoid a self-hash cycle. Any missing or altered current member fails.
    """
    contract = json.loads(
        (package / "code/configs/public_input_source_identities.json").read_text("utf-8")
    )
    expected: dict[str, str] = contract["groups"][group]["current_sources_sha256"]
    if not expected:
        raise ValueError("An adapted-source contract cannot be empty.")
    for relative, digest in expected.items():
        if file_sha256(checked_path(package, relative)) != digest:
            raise ValueError("Adapted input source differs: " + relative)
    return expected


def write_public_protocol(output: Path, config: dict[str, Any], scope: str) -> None:
    """Record the actual public scientific design, not a historic approval receipt."""
    text = (
        "# Public execution protocol\n\n"
        + scope
        + "\n\nThis record is generated from the supplied scientific configuration. "
        "It is not a historical approval or acquisition log. Original provider "
        "bytes and adapted source identities are checked separately.\n\n```json\n"
        + json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n```\n"
    )
    with (output / "protocol.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
