"""Offline failure and source-integrity checks for explicitly selected runtimes."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import paper2_alignment.p11_baselines as baselines
import paper2_alignment.runtime_dependencies as runtime

ROOT = Path(__file__).resolve().parents[2]


def test_vendored_source_identity_includes_unchanged_license() -> None:
    identity = runtime.paste2_source_identity(ROOT)
    assert len(identity) == 7
    assert all(key.startswith("code/src/third_party/paste2/") for key in identity)
    license_path = "code/src/third_party/paste2/LICENSE"
    assert identity[license_path] == hashlib.sha256((ROOT / license_path).read_bytes()).hexdigest()


def test_changed_vendor_source_fails_before_loading_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = ROOT / "code/src/third_party/paste2"
    target = tmp_path / "code/src/third_party/paste2"
    shutil.copytree(source, target)
    with (target / "helper.py").open("a", encoding="utf-8") as stream:
        stream.write("\n# Synthetic changed-source fixture\n")
    implementation = tmp_path / "code/src/paper2_alignment/runtime_dependencies.py"
    implementation.parent.mkdir()
    implementation.write_text("# Synthetic installed layout\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "__file__", str(implementation))
    with pytest.raises(ValueError, match="Frozen PASTE2 source differs: helper.py"):
        baselines.load_paste2(tmp_path)


def test_missing_dependencies_fail_without_search_path_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = sys.path.copy()

    def absent(distribution: str) -> str:
        raise importlib.metadata.PackageNotFoundError(distribution)

    def forbidden(name: str) -> Any:
        raise AssertionError("Dependencies must not be imported after a failed version check")

    monkeypatch.setattr(runtime.importlib.metadata, "version", absent)
    monkeypatch.setattr(runtime.importlib, "import_module", forbidden)
    with pytest.raises(RuntimeError, match="No cached environment is searched"):
        runtime.require_runtime("paste2")
    assert sys.path == original


def test_version_mismatch_is_not_silently_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime.importlib.metadata, "version", lambda distribution: "0.0.0")
    with pytest.raises(RuntimeError, match="h5py==3.11.0 required; found 0.0.0"):
        runtime.require_runtime("inputs")


def test_selected_python_version_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    versions = {distribution: value for distribution, value in runtime._PACKAGES.values()}
    monkeypatch.setattr(runtime.importlib.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(runtime.sys, "version_info", (3, 11, 0))
    with pytest.raises(RuntimeError, match="Python 3.10 is required"):
        runtime.require_runtime("inputs")


def test_dependency_provenance_omits_machine_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "module.py"
    path.write_text("# Synthetic dependency module\n", encoding="utf-8")
    versions = {distribution: value for distribution, value in runtime._PACKAGES.values()}
    monkeypatch.setattr(runtime.importlib.metadata, "version", versions.__getitem__)
    modules = {
        name: SimpleNamespace(__file__=str(path), __version__=version)
        for name, (_, version) in runtime._PACKAGES.items()
    }
    monkeypatch.setattr(runtime.importlib, "import_module", modules.__getitem__)
    identity = runtime.require_runtime("inputs")
    assert set(identity) == {"numpy", "scipy", "h5py"}
    assert str(tmp_path) not in json.dumps(identity)
    assert all(row["module_filename"] == "module.py" for row in identity.values())
    assert identity["h5py"]["module_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_imported_version_must_match_distribution_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = {distribution: value for distribution, value in runtime._PACKAGES.values()}
    monkeypatch.setattr(runtime.importlib.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(
        runtime.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(tmp_path / "module.py"), __version__="0.0.0"),
    )
    with pytest.raises(RuntimeError, match="Imported module differs"):
        runtime.require_runtime("inputs")


def test_paste2_loader_uses_vendored_package_without_mutating_search_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = sys.path.copy()
    expected = ROOT / "code/src/third_party/paste2/PASTE2.py"
    module = SimpleNamespace(__file__=str(expected))
    monkeypatch.setattr(baselines, "require_runtime", lambda profile: {})
    names = []

    def selected(name: str) -> Any:
        names.append(name)
        return module

    monkeypatch.setattr(baselines.importlib, "import_module", selected)
    loaded, identity = baselines.load_paste2(ROOT)
    assert loaded is module and names == ["third_party.paste2.PASTE2"]
    assert identity["commit"] == "8d34bb4a49e9370493749345f45d3d20e80e35bb"
    assert len(identity["files"]) == 7 and sys.path == original


def test_unexpected_same_name_package_origin_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(baselines, "require_runtime", lambda profile: {})
    monkeypatch.setattr(
        baselines.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(tmp_path / "PASTE2.py")),
    )
    with pytest.raises(ValueError, match="Unexpected PASTE2 module origin"):
        baselines.load_paste2(ROOT)


def test_unknown_runtime_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown runtime"):
        runtime.require_runtime("unregistered")


def test_installed_layout_uses_module_sibling_sources_without_a_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = tmp_path / "site-packages"
    implementation = installed / "paper2_alignment/runtime_dependencies.py"
    implementation.parent.mkdir(parents=True)
    implementation.write_text("# Synthetic installed layout\n", encoding="utf-8")
    target = installed / "third_party/paste2"
    shutil.copytree(runtime.paste2_source_directory(), target)
    monkeypatch.setattr(runtime, "__file__", str(implementation))
    identities = runtime.paste2_source_identity(tmp_path / "unrelated-working-directory")
    assert len(identities) == 7
    assert all(key.startswith("third_party/paste2/") for key in identities)
    assert runtime.paste2_source_directory() == target


def test_changed_installed_source_cannot_be_replaced_with_a_cached_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    implementation = tmp_path / "paper2_alignment/runtime_dependencies.py"
    implementation.parent.mkdir()
    implementation.write_text("# Synthetic installed layout\n", encoding="utf-8")
    folder = tmp_path / "third_party/paste2"
    shutil.copytree(runtime.paste2_source_directory(), folder)
    (folder / "PASTE2.py").write_text("# deliberately changed source\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "__file__", str(implementation))
    with pytest.raises(ValueError, match="Frozen PASTE2 source differs"):
        runtime.paste2_source_identity(tmp_path)
