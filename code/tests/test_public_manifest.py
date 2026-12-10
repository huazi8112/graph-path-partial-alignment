"""Distribution identity must fail on altered, omitted or unlisted source files."""

from __future__ import annotations

import hashlib
from pathlib import Path

from check_public_source import manifest_findings


def _manifest(root: Path, name: str = "example.py") -> None:
    content = b"value = 1\n"
    (root / name).write_bytes(content)
    (root / "MANIFEST.sha256").write_text(
        hashlib.sha256(content).hexdigest() + "  " + name + "\n", encoding="utf-8"
    )


def test_complete_manifest_accepts_exact_bytes(tmp_path: Path) -> None:
    _manifest(tmp_path)
    assert manifest_findings(tmp_path) == []


def test_modified_manifest_member_fails(tmp_path: Path) -> None:
    _manifest(tmp_path)
    (tmp_path / "example.py").write_text("value = 2\n", encoding="utf-8")
    assert "manifest_hash_mismatch" in {item.category for item in manifest_findings(tmp_path)}


def test_missing_and_unlisted_files_fail(tmp_path: Path) -> None:
    _manifest(tmp_path)
    (tmp_path / "example.py").unlink()
    (tmp_path / "unexpected.py").write_text("pass\n", encoding="utf-8")
    assert {item.category for item in manifest_findings(tmp_path)} == {
        "missing_or_linked_manifest_member",
        "unlisted_manifest_member",
    }


def test_manifest_cannot_include_itself_or_parent(tmp_path: Path) -> None:
    _manifest(tmp_path)
    with (tmp_path / "MANIFEST.sha256").open("a", encoding="utf-8") as handle:
        for name in ["MANIFEST.sha256", "../outside.py"]:
            handle.write("0" * 64 + "  " + name + "\n")
    assert (
        sum(
            item.category == "unsafe_or_circular_manifest_entry"
            for item in manifest_findings(tmp_path)
        )
        == 2
    )


def test_duplicate_manifest_member_fails(tmp_path: Path) -> None:
    _manifest(tmp_path)
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text(manifest.read_text("utf-8") * 2, encoding="utf-8")
    assert "duplicate_manifest_entry" in {item.category for item in manifest_findings(tmp_path)}
