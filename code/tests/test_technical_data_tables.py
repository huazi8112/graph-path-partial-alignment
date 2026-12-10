"""Independent checks of common coverage, direction and scientific source binding."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from paper2_alignment.endpoint_figure_inputs import file_digest
from paper2_alignment.technical_data_tables import (
    _benchmark_display,
    _bound,
    build_technical_tables,
    common_endpoint_metrics,
)


def test_benchmark_display_uses_explicit_decimal_half_up() -> None:
    """Decimal ties retain the declared display rule without changing the mean."""
    assert _benchmark_display(0.2125) == "0.213"
    assert _benchmark_display(0.8125) == "0.813"
    assert _benchmark_display(0.5625) == "0.563"


def test_endpoint_errors_use_common_sets_with_nonidentity_endpoint_order() -> None:
    """Noncommon correct points must not dilute the common-set directional error."""
    source = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
    target = source[[2, 0, 1]]
    first = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]) / 3
    second = np.eye(3) / 3
    metrics = common_endpoint_metrics(
        {"first": first, "second": second},
        source,
        target,
        np.array([7, 11, 13]),
        np.array([13, 7, 11]),
    )
    assert metrics["first"] == (1.0, 0.0, 0.0)
    assert metrics["second"] == (0.0, 5.0, 6.0)
    # Source rows 0,1 and target columns 1,2 are common. In the second
    # coupling forward errors are (2,8), reverse errors (10,2).
    own_target_error = np.linalg.norm(source - target, axis=1).mean()
    assert metrics["second"][1] != own_target_error


def test_empty_common_coverage_is_explicitly_rejected() -> None:
    coords = np.array([[0.0, 0.0], [1.0, 0.0]])
    plans = {"left": np.diag([1.0, 0.0]), "right": np.diag([0.0, 1.0])}
    with pytest.raises(ValueError, match="No common"):
        common_endpoint_metrics(plans, coords, coords, np.array([1, 2]), np.array([1, 2]))


def test_selected_source_binding_ignores_unneeded_historical_members(tmp_path: Path) -> None:
    """A selected numeric file is bound without requiring old protocols or scripts."""
    path = tmp_path / "reference" / "case.npz"
    path.parent.mkdir()
    path.write_bytes(b"small scientific fixture")
    seal = tmp_path / "reference_seal.json"
    seal.write_text(
        json.dumps(
            {
                "runs/research/old_alias/reference/case.npz": file_digest(path),
                "runs/research/old_alias/unneeded_history.py": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    assert _bound(tmp_path, seal.name, [path]) == [seal, path]
    path.write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="failed its seal"):
        _bound(tmp_path, seal.name, [path])


def test_table_overrides_cannot_escape_selected_resource_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="relative input"):
        build_technical_tables(tmp_path, {"technical_scores": "../unselected"})
    with pytest.raises(ValueError, match="Unknown"):
        build_technical_tables(tmp_path, {"unknown": "runs/quality/example_001"})


def test_d1_only_does_not_require_start_or_endpoint_runs(tmp_path: Path) -> None:
    """One constant-F1 cohort file suffices; every D4-D6 resource is absent."""
    run = tmp_path / "numeric_scores"
    run.mkdir()
    path = run / "matched_strata_scores.csv"
    rows = []
    for stratum, count in (("phase2a_zero_exposure", 32), ("phase2b_geometry_exposure", 20)):
        for case in range(count):
            for method in ("A", "B", "E", "F", "G", "H", "I"):
                rows.append(
                    {
                        "case": str(case),
                        "stratum": stratum,
                        "method": method,
                        "hard_worst_pair_f1": "" if method == "I" else "1.0",
                        "numerical_pair_f1": "" if method in {"F", "G"} else "0.5",
                        "numerical_support_f1": "0.75",
                        "reference_excluded_by_hard_witness": "False",
                        "numerical_loss": "0",
                        "hard_minimum_exact": "0",
                    }
                )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tables, sources = build_technical_tables(tmp_path, {"technical_scores": "numeric_scores"}, {1})
    assert set(tables) == {1}
    assert sources == [path]
    assert tables[1][1] == ["Ambient graph partial GW", "1.000", "0.500", "1.000", "0.500"]
    assert tables[1][-1] == ["Native PASTE2", "--", "0.500", "--", "0.500"]
