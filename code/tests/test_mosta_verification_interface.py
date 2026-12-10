"""Explicit MOSTA source selection and verification-only output isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from frozen.mosta_path_diagnostic import verify_saved_results as verify


def test_fresh_and_selected_mosta_runs_use_separate_audit_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    source = Path("runs/research/mosta_path_diagnostic_002")
    output = Path("runs/quality/mosta_independent_verification_001")
    assert verify.verification_paths(source, output) == (tmp_path / source, tmp_path / output)
    assert verify.verification_paths(source, None) == (tmp_path / source, tmp_path / source)
    assert not (tmp_path / source).exists()
    assert not (tmp_path / output).exists()


def test_verification_paths_reject_escaping_source_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="MOSTA run"):
        verify.verification_paths(Path("../outside"), None)
    with pytest.raises(ValueError, match="output"):
        verify.verification_paths(Path("runs/research/mosta_001"), Path("../outside"))


def test_public_natural_recipes_include_independent_checks_before_sealing() -> None:
    package = Path(__file__).resolve().parents[2]
    tasks = json.loads((package / "code/configs/reproduction_tasks.json").read_text("utf-8"))[
        "tasks"
    ]
    for name in ("dlpfc_paths", "dlpfc_expression", "xenium_paths", "mosta_verification"):
        stages = [stage["name"] for stage in tasks[name]["stages"]]
        assert stages.index("verify") < stages.index("seal")
    arguments = tasks["mosta_verification"]["stages"][0]["arguments"]
    assert arguments == [
        "--mosta-run",
        "runs/research/mosta_path_diagnostic_001",
        "--output",
        "{run_directory}",
    ]
