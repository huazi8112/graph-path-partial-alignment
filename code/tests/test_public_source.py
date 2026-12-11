"""Independent negative fixtures for the source-only distribution preflight."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from check_public_source import scan_source


def _source(root: Path, text: str) -> None:
    target = root / "code" / "src" / "example.py"
    target.parent.mkdir(parents=True)
    target.write_text(text, encoding="utf-8")


def test_regular_source_passes(tmp_path: Path) -> None:
    _source(tmp_path, "def square(x: float) -> float:\n    return x * x\n")
    count, findings = scan_source(tmp_path)
    assert count == 1 and not findings


@pytest.mark.parametrize("folder", [".local", "runs", "manuscript", ".git"])
def test_distribution_rejects_non_source_directory(tmp_path: Path, folder: str) -> None:
    (tmp_path / folder).mkdir()
    _, findings = scan_source(tmp_path)
    assert any(item.category == "non_source_directory" for item in findings)


def test_binary_disguised_as_source_is_rejected(tmp_path: Path) -> None:
    _source(tmp_path, "")
    (tmp_path / "code/src/example.py").write_bytes(b"PK\x03\x04\x00fixture")
    _, findings = scan_source(tmp_path)
    assert any(item.category == "binary_or_document_payload" for item in findings)


def test_secret_location_is_reported_without_secret_value(tmp_path: Path) -> None:
    synthetic = "ghp_" + "x" * 36
    _source(tmp_path, 'key = "' + synthetic + '"\n')
    _, findings = scan_source(tmp_path)
    assert any(item.category == "credential_token" and item.line == 1 for item in findings)
    assert synthetic not in repr(findings)


def test_personal_home_is_rejected(tmp_path: Path) -> None:
    prefix = "C:" + "/" + "Users/"
    _source(tmp_path, 'path = "' + prefix + 'fixture_user/work"\n')
    _, findings = scan_source(tmp_path)
    assert any(item.category == "personal_home_path" for item in findings)


def test_result_json_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / "code/configs/example.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"nested": {"grid_scores": [0.5]}}', encoding="utf-8")
    _, findings = scan_source(tmp_path)
    assert any(item.category == "stored_result_fields" for item in findings)


def test_known_rejection_fixture_does_not_allow_other_credentials(tmp_path: Path) -> None:
    target = tmp_path / "code/tests/test_merfish_expression_acquisition.py"
    target.parent.mkdir(parents=True)
    known = "https://" + "user:pass@" + "zenodo.org/file"
    other = "https://" + "account:password@" + "example.invalid/file"
    target.write_text(repr(known) + "\n" + repr(other), encoding="utf-8")
    _, findings = scan_source(tmp_path)
    assert len(findings) == 1
    assert findings[0].category == "credential_url" and findings[0].line == 2


def test_non_utf8_file_is_not_silently_skipped(tmp_path: Path) -> None:
    _source(tmp_path, "")
    (tmp_path / "code/src/example.py").write_bytes(b"\xff\xfe")
    _, findings = scan_source(tmp_path)
    assert any(item.category == "non_utf8_payload" for item in findings)


def test_data_documentation_is_allowed_but_unreviewed_observations_are_rejected(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "README.md").write_text("Public data preparation instructions.\n", encoding="utf-8")
    _, findings = scan_source(tmp_path)
    assert not findings
    (folder / "private.csv").write_text("unreviewed,observations\n", encoding="utf-8")
    _, findings = scan_source(tmp_path)
    assert any(item.path == "data/private.csv" for item in findings)


def test_unreviewed_binary_example_is_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "examples/offline_replay"
    folder.mkdir(parents=True)
    (folder / "SHA256SUMS.txt").write_text("changed manifest\n", encoding="utf-8")
    (folder / "unknown.npz").write_bytes(b"PK\x03\x04\x00fixture")
    _, findings = scan_source(tmp_path)
    assert any(item.path.endswith("unknown.npz") for item in findings)


@pytest.fixture
def graphical_abstract_payload() -> bytes:
    """Read the actual released documentation figure rather than a synthetic stand-in."""
    root = Path(__file__).resolve().parents[2]
    return (root / "docs/assets/graphical_abstract.png").read_bytes()


def test_reviewed_graphical_abstract_passes(
    tmp_path: Path, graphical_abstract_payload: bytes
) -> None:
    target = tmp_path / "docs/assets/graphical_abstract.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(graphical_abstract_payload)
    count, findings = scan_source(tmp_path)
    assert count == 1 and not findings


def test_changed_graphical_abstract_is_rejected(
    tmp_path: Path, graphical_abstract_payload: bytes
) -> None:
    target = tmp_path / "docs/assets/graphical_abstract.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(graphical_abstract_payload + b"\x00changed")
    _, findings = scan_source(tmp_path)
    assert any(item.category == "reviewed_documentation_asset_hash_mismatch" for item in findings)


def test_reviewed_asset_path_does_not_hide_credentials(tmp_path: Path) -> None:
    target = tmp_path / "docs/assets/graphical_abstract.png"
    target.parent.mkdir(parents=True)
    target.write_text("ghp_" + "x" * 36, encoding="utf-8")
    _, findings = scan_source(tmp_path)
    categories = {item.category for item in findings}
    assert {"reviewed_documentation_asset_hash_mismatch", "credential_token"} <= categories


@pytest.mark.parametrize(
    "relative",
    ["docs/assets/other.png", "docs/assets/graphical_abstract.pdf", "docs/graphical_abstract.png"],
)
def test_reviewed_image_is_rejected_at_other_paths(
    tmp_path: Path, graphical_abstract_payload: bytes, relative: str
) -> None:
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(graphical_abstract_payload)
    _, findings = scan_source(tmp_path)
    assert any(item.path == relative and item.category == "non_source_file" for item in findings)


@pytest.mark.parametrize("relative", ["code/src/example.py", "docs/assets/graphical_abstract.png"])
def test_multiple_link_metadata_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graphical_abstract_payload: bytes,
    relative: str,
) -> None:
    """Model filesystem link-count metadata without requiring link-creation rights."""
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(graphical_abstract_payload if target.suffix == ".png" else b"value = 1\n")
    original_stat = Path.stat

    def linked_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        info = original_stat(path, follow_symlinks=follow_symlinks)
        if path != target:
            return info
        fields = list(info)
        fields[3] = 2  # The stat tuple's st_nlink field, supplied by the filesystem.
        return os.stat_result(fields)

    monkeypatch.setattr(Path, "stat", linked_stat)
    _, findings = scan_source(tmp_path)
    assert sum(item.category == "hard_linked_file" for item in findings) == 1


def test_reviewed_asset_symbolic_link_metadata_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graphical_abstract_payload: bytes
) -> None:
    target = tmp_path / "docs/assets/graphical_abstract.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(graphical_abstract_payload)
    original_is_symlink = Path.is_symlink

    def linked(path: Path) -> bool:
        return path == target or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", linked)
    _, findings = scan_source(tmp_path)
    assert any(item.path == target.relative_to(tmp_path).as_posix() for item in findings)
    assert any(item.category == "linked_file" for item in findings)


def test_unreadable_file_does_not_return_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _source(tmp_path, "value = 1\n")

    def deny_read(path: Path) -> bytes:
        raise PermissionError("Synthetic unreadable fixture")

    monkeypatch.setattr(Path, "read_bytes", deny_read)
    with pytest.raises(PermissionError):
        scan_source(tmp_path)
