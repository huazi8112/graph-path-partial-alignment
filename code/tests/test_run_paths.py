"""Check legacy path resolution and exact migration compatibility boundaries."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from paper2_alignment.run_paths import resolve_project_path, source_matches


def test_moved_descendants_and_current_paths_resolve_identically(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/run_path_migration.json").write_text(
        json.dumps({"paths": {"runs/old": "runs/research/new_001"}}), encoding="utf-8"
    )
    expected = tmp_path / "runs/research/new_001/inputs.npz"
    assert resolve_project_path(tmp_path, "runs/old/inputs.npz") == expected
    assert resolve_project_path(tmp_path, expected) == expected
    assert resolve_project_path(tmp_path, "runs/older") == tmp_path / "runs/older"


@pytest.mark.parametrize("target", ["../outside", "runs/../../outside"])
def test_mapping_cannot_escape_project(tmp_path: Path, target: str) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/run_path_migration.json").write_text(
        json.dumps({"paths": {"runs/old": target}}), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        resolve_project_path(tmp_path, "runs/old/data.npz")


def test_source_compatibility_requires_exact_pair_and_original_zip(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "configs").mkdir()
    relative = "scripts/run_e03b.py"
    original, updated = b"original reader", b"relocated reader"
    expected = hashlib.sha256(original).hexdigest()
    (tmp_path / relative).write_bytes(updated)
    record = {
        "paths": {},
        "source_compatibility": {
            relative: {
                "before_sha256": expected,
                "after_sha256": hashlib.sha256(updated).hexdigest(),
            }
        },
    }
    (tmp_path / "configs/run_path_migration.json").write_text(json.dumps(record), encoding="utf-8")
    archive = tmp_path / "snapshot.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(relative, original)
    assert source_matches(tmp_path, relative, expected, archive)
    assert not source_matches(tmp_path, relative, expected, tmp_path / "missing.zip")
    (tmp_path / relative).write_bytes(b"unexpected edit")
    assert not source_matches(tmp_path, relative, expected, archive)
