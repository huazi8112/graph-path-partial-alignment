"""The all-plan freeze must pass before any archived structural coordinates."""

import json
from pathlib import Path

import pytest

from run_merfish_complete_baselines import evaluate_saved_plans, execute_case, terminal_status


def test_reference_evaluation_requires_all_plan_freeze(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="plans_frozen"):
        evaluate_saved_plans(tmp_path)


def test_partial_plan_freeze_cannot_open_reference(tmp_path: Path) -> None:
    (tmp_path / "plans_frozen.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Complete plan catalog"):
        evaluate_saved_plans(tmp_path)


def test_worker_saved_pass_needs_successful_process_exit(tmp_path: Path) -> None:
    (tmp_path / "status.json").write_text('{"execution":"PASS"}', encoding="utf-8")
    assert terminal_status(tmp_path, {"returncode": 1, "timed_out": False})["execution"] == "FAIL"
    assert terminal_status(tmp_path, {"returncode": 0, "timed_out": True})["execution"] == "TIMEOUT"
    assert terminal_status(tmp_path, {"returncode": 0, "timed_out": False})["execution"] == "PASS"


def test_launch_error_is_a_preserved_terminal_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = {"case_id": "synthetic_case"}
    directory = tmp_path / "cases/synthetic_case"
    directory.mkdir(parents=True)

    def cannot_launch(*args: object, **kwargs: object) -> None:
        raise OSError("Synthetic process launch failure")

    monkeypatch.setattr("run_merfish_complete_baselines.subprocess.Popen", cannot_launch)
    result = execute_case(tmp_path, case, 1.0)
    assert result["returncode"] is None
    assert "Synthetic process launch failure" in result["supervisor_error"]
    saved = json.loads((directory / "supervisor.json").read_text(encoding="utf-8"))
    assert saved["case_id"] == "synthetic_case"
    assert terminal_status(directory, saved)["execution"] == "FAIL"
