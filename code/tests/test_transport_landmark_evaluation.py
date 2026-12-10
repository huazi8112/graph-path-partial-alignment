"""Small invented transport/reference arrays, independent of all natural data."""

import json

import numpy as np
import pytest

from paper2_alignment.transport_landmark_evaluation import evaluate_landmarks


def test_barycenter_can_beat_nearest_target_distance_and_covariance_is_reported() -> None:
    atoms = np.array([[0.0, 0.0], [2.0, 0.0]])
    capacity = np.array([0.5, 0.5])
    plan = np.array([[0.25, 0.25], [0.0, 0.5]])
    result = evaluate_landmarks(
        atoms, atoms, capacity, plan, atoms, np.array([[1.0, 0.0], [2.0, 0.0]]), 2.0
    )
    first = result["rows"][0]
    assert first["prediction"] == [1.0, 0.0]
    assert first["nearest_target_atom_distance"] == 1
    assert first["error_target_units"] == 0
    assert first["conditional_covariance_trace"] == first["conditional_rms_spread"] == 1
    summary = result["summary"]
    assert summary["reference_coverage"] == 1
    assert summary["covered_mean_error_target_diagonal"] == 0
    assert summary["all_reference_mean_unit_abstention_loss"] == 0
    assert summary["queried_row_mass_fraction_minimum"] == 1
    assert summary["covered_mean_conditional_rms_spread"] == 0.5
    json.dumps(result, allow_nan=False)
    np.testing.assert_array_equal(plan, [[0.25, 0.25], [0, 0.5]])


def test_zero_and_exact_tolerance_rows_abstain_keep_all_reference_denominator() -> None:
    source = np.column_stack((np.arange(3.0), np.zeros(3)))
    target = np.array([[0.0, 0.0], [10.0, 0.0]])
    result = evaluate_landmarks(
        source,
        target,
        np.array([0.4, 0.3, 0.3]),
        np.array([[0.0, 0.0], [1e-12, 0.0], [0.0, 0.3]]),
        source,
        np.zeros((3, 2)),
        1.0,
    )
    rows, summary = result["rows"], result["summary"]
    assert [row["covered"] for row in rows] == [False, False, True]
    assert rows[0]["prediction"] is rows[1]["error_target_diagonal"] is None
    assert rows[1]["conditional_covariance_trace"] is None
    assert summary["covered_reference_count"] == 1
    assert summary["reference_count"] == 3
    assert summary["reference_coverage"] == pytest.approx(1 / 3)
    assert summary["covered_mean_error_target_diagonal"] == 10
    assert summary["all_reference_mean_unit_abstention_loss"] == 4
    assert summary["queried_row_mass_fraction_minimum"] == 0
    assert summary["queried_row_mass_fraction_range"] == 1


def test_exact_nearest_source_ties_take_lowest_atom_index() -> None:
    result = evaluate_landmarks(
        np.array([[-1.0, 0.0], [1.0, 0.0]]),
        np.array([[0.0, 0.0], [2.0, 0.0]]),
        np.array([0.5, 0.5]),
        np.diag([0.5, 0.5]),
        np.array([[0.0, 0.0]]),
        np.array([[0.0, 0.0]]),
        2.0,
    )
    assert result["rows"][0]["source_atom_index"] == 0
    assert result["rows"][0]["prediction"] == [0.0, 0.0]
    assert result["rows"][0]["nearest_source_atom_distance"] == 1


def test_two_dimensional_conditional_trace_and_normalized_spread() -> None:
    result = evaluate_landmarks(
        np.zeros((1, 2)),
        np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]),
        np.ones(1),
        np.array([[0.25, 0.25, 0.5]]),
        np.zeros((1, 2)),
        np.array([[0.5, 1.0]]),
        2.0,
    )
    row = result["rows"][0]
    assert row["prediction"] == [0.5, 1.0]
    assert row["conditional_covariance_trace"] == pytest.approx(1.75)
    assert row["conditional_rms_spread_target_diagonal"] == pytest.approx(np.sqrt(1.75) / 2)
    assert row["error_target_diagonal"] == 0


def test_all_abstain_has_null_conditional_summaries_and_unit_all_reference_loss() -> None:
    points = np.zeros((1, 2))
    result = evaluate_landmarks(points, points, np.ones(1), np.zeros((1, 1)), points, points, 1)
    summary = result["summary"]
    assert summary["reference_coverage"] == 0
    assert summary["covered_mean_error_target_diagonal"] is None
    assert summary["covered_median_error_target_diagonal"] is None
    assert summary["covered_maximum_error_target_diagonal"] is None
    assert summary["covered_mean_conditional_rms_spread"] is None
    assert summary["all_reference_mean_unit_abstention_loss"] == 1
    json.dumps(result, allow_nan=False)


def test_overflowing_normalized_distance_rejected_even_for_abstained_query() -> None:
    points = np.zeros((1, 2))
    with pytest.raises(ValueError, match="Normalized nearest-target distance"):
        evaluate_landmarks(
            points, np.ones((1, 2)), np.ones(1), np.zeros((1, 1)), points, points, 1e-320
        )


@pytest.mark.parametrize(
    "name,value",
    [
        ("source_atoms", np.zeros((1, 3))),
        ("target_atoms", np.array([[np.nan, 0.0]])),
        ("source_capacity", np.zeros(1)),
        ("source_capacity", np.ones(2)),
        ("plan", np.array([[-1e-15]])),
        ("plan", np.array([[np.inf]])),
        ("plan", np.ones((1, 2))),
        ("source_reference", np.zeros((0, 2))),
        ("target_reference", np.zeros((2, 2))),
        ("target_reference", np.array([[0.0, np.inf]])),
        ("target_diagonal", 0.0),
        ("row_mass_atol", -1.0),
    ],
)
def test_invalid_shapes_nonfinite_or_negative_inputs_rejected(name: str, value: object) -> None:
    arguments = {
        "source_atoms": np.zeros((1, 2)),
        "target_atoms": np.zeros((1, 2)),
        "source_capacity": np.ones(1),
        "plan": np.ones((1, 1)),
        "source_reference": np.zeros((1, 2)),
        "target_reference": np.zeros((1, 2)),
        "target_diagonal": 1.0,
        "row_mass_atol": 1e-12,
    }
    arguments[name] = value
    with pytest.raises(ValueError):
        evaluate_landmarks(**arguments)
