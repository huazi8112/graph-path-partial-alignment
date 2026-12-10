"""A raw-input root must not expose old research runs to a fresh reproduction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import frozen_runtime


def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    package, output, resource, provider = [tmp_path / name for name in ["pkg", "out", "res", "raw"]]
    config = package / "code/configs"
    config.mkdir(parents=True)
    (config / "data_sources.json").write_text(
        json.dumps({"files": [{"path": "data/raw/input.bin"}]}), encoding="utf-8"
    )
    raw = provider / "data/raw"
    raw.mkdir(parents=True)
    (raw / "input.bin").write_bytes(b"raw")
    (raw / "old_receipt.json").write_text("{}", encoding="utf-8")
    history = provider / "runs/research/old"
    history.mkdir(parents=True)
    (history / "result.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(frozen_runtime, "package_root", lambda _: package)
    monkeypatch.setenv("PAPER_OUTPUT_ROOT", str(output))
    monkeypatch.setenv("PAPER_RESOURCE_ROOT", str(resource))
    monkeypatch.setenv("PAPER_PROVIDER_ROOT", str(provider))
    return output, provider


def test_declared_raw_path_resolves_from_explicit_provider_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, provider = _roots(tmp_path, monkeypatch)
    assert (
        frozen_runtime.input_path(output / "data/raw/input.bin") == provider / "data/raw/input.bin"
    )


@pytest.mark.parametrize("relative", ["runs/research/old/result.json", "data/raw/old_receipt.json"])
def test_raw_root_cannot_supply_history_or_unlisted_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str
) -> None:
    output, _ = _roots(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError, match="Required input is not bundled"):
        frozen_runtime.input_path(output / relative)


def test_provider_glob_excludes_unlisted_old_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, _ = _roots(tmp_path, monkeypatch)
    assert list(frozen_runtime.input_glob(output / "data/raw")) == [output / "data/raw/input.bin"]
