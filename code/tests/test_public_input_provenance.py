"""Independent file-contract checks: changed bytes, missing sources and path escape fail."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from public_input_provenance import checked_path, provider_files, verify_source_contract


def test_adapted_source_contract_does_not_accept_historical_hash(tmp_path: Path) -> None:
    """A historical identity describes provenance and never bypasses the current gate."""
    source = tmp_path / "code/input.py"
    source.parent.mkdir()
    source.write_bytes(b"current implementation")
    config = tmp_path / "code/configs"
    config.mkdir()
    current = hashlib.sha256(source.read_bytes()).hexdigest()
    contract = {
        "groups": {
            "fixture": {
                "current_sources_sha256": {"code/input.py": current},
                "historical_sources_sha256": {
                    "code/input.py": hashlib.sha256(b"historical implementation").hexdigest()
                },
            }
        }
    }
    (config / "public_input_source_identities.json").write_text(json.dumps(contract), "utf-8")
    assert verify_source_contract(tmp_path, "fixture") == {"code/input.py": current}
    source.write_bytes(b"historical implementation")
    with pytest.raises(ValueError, match="Adapted input source differs"):
        verify_source_contract(tmp_path, "fixture")
    source.unlink()
    with pytest.raises(FileNotFoundError):
        verify_source_contract(tmp_path, "fixture")


def test_public_container_contract_checks_bytes_and_selected_subset(tmp_path: Path) -> None:
    """A selected pair need not obtain unrelated samples; altered same-size data fail."""
    config = tmp_path / "package/code/configs"
    config.mkdir(parents=True)
    resources = tmp_path / "resources"
    resources.mkdir()
    (resources / "first.bin").write_bytes(b"original")
    records = [
        {
            "family": "fixture",
            "path": "first.bin",
            "bytes": 8,
            "sha256": hashlib.sha256(b"original").hexdigest(),
        },
        {"family": "fixture", "path": "second.bin", "bytes": 1, "sha256": "unused"},
    ]
    (config / "data_sources.json").write_text(json.dumps({"files": records}), "utf-8")
    package = tmp_path / "package"
    assert provider_files(package, resources, "fixture", ["first.bin"]) == [records[0]]
    with pytest.raises(ValueError, match="not declared"):
        provider_files(package, resources, "fixture", ["not_declared.bin"])
    (resources / "first.bin").write_bytes(b"modified")
    with pytest.raises(ValueError, match="identity differs"):
        provider_files(package, resources, "fixture", ["first.bin"])


def test_public_paths_cannot_escape_selected_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        checked_path(tmp_path, "../unrelated.bin")
    with pytest.raises(ValueError, match="relative"):
        checked_path(tmp_path, str(tmp_path / "absolute.bin"))
