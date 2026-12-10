"""The full-paper dispatcher must cover every figure and propagate real failures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from rebuild_paper_figures import FIGURES, plan_figures, run_step


def test_complete_plan_has_all_figures_and_coalesces_shared_preparation(tmp_path: Path) -> None:
    steps = plan_figures(
        list(FIGURES), tmp_path, tmp_path, tmp_path / "out", "runs/research/mosta_001"
    )
    names = {step.name for step in steps}
    assert {"f1", "f2", "f3", "f4", "s1", "s4", "s5", "s6", "s7", "s8", "s11", "s13"} <= names
    assert {"s2_s3", "natural_supplement"} <= names
    assert sum(step.name == "prepare_native_context" for step in steps) == 1
    assert sum(step.name == "prepare_workflow" for step in steps) == 1
    assert sum(step.name == "prepare_xenium_coverage" for step in steps) == 1
    assert all(step.script.endswith(".py") for step in steps)


def test_theory_plan_does_not_require_raw_or_native_context(tmp_path: Path) -> None:
    steps = plan_figures(
        ["s2", "s3"], tmp_path, tmp_path, tmp_path / "out", "runs/research/mosta_001"
    )
    assert [step.name for step in steps] == ["s2_s3"]
    with pytest.raises(ValueError, match="relative"):
        plan_figures(["s10"], tmp_path, tmp_path, tmp_path, "../outside")


def test_merfish_selected_verification_epoch_reaches_all_four_consumers(tmp_path: Path) -> None:
    selected = "runs/quality/merfish_complete_verification_002"
    steps = plan_figures(
        ["f4", "s7", "s8", "s13"], tmp_path, tmp_path, tmp_path, "runs/research/mosta_001", selected
    )
    assert {step.name for step in steps} == {"f4", "s7", "s8", "s13"}
    for step in steps:
        index = step.arguments.index("--verification-run")
        assert step.arguments[index + 1] == selected
    with pytest.raises(ValueError, match="relative"):
        plan_figures(["f4"], tmp_path, tmp_path, tmp_path, "mosta", "../unverified")


@pytest.mark.parametrize(
    "code", ["print('{}');raise SystemExit(7)", 'print(\'{"status":"FAIL"}\')']
)
def test_dispatcher_fails_on_exit_or_failure_receipt(tmp_path: Path, code: str) -> None:
    log = tmp_path / "child.log"
    with pytest.raises(RuntimeError, match="failed"):
        run_step([sys.executable, "-B", "-c", code], log, 30)
    assert log.is_file()


def test_success_receipt_is_preserved(tmp_path: Path) -> None:
    records = run_step(
        [sys.executable, "-B", "-c", 'print(\'{"status":"WARNING","new_fits":0}\')'],
        tmp_path / "ok.log",
        30,
    )
    assert records == [{"status": "WARNING", "new_fits": 0}]
