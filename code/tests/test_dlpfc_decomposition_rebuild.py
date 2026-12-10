"""Independent checks of coverage partitioning and unchanged conditional predictions."""

from __future__ import annotations

import numpy as np
import pytest

from frozen.dlpfc_expression_error_decomposition import decompose_expression_error as replay


def test_coverage_contributions_use_all_four_strata_and_fixed_denominator() -> None:
    pp = (np.array([1.0, 2.0, 3.0, 4.0, 8.0]), np.array([True, True, False, False, True]))
    ss = (np.array([2.0, 4.0, 1.0, 4.0, 0.0]), np.array([True, False, True, False, False]))
    exposed = np.array([True, True, True, True, False])
    rows = replay.coverage_rows(pp, ss, exposed)
    assert [row["n"] for row in rows] == [1, 1, 1, 1]
    assert [row["contribution"] for row in rows] == [0.25, 0.5, -0.5, 0.0]
    assert replay.independent_coverage_check(pp, ss, exposed, rows) == 0.0
    rows[0]["contribution"] = 0.5
    with pytest.raises(ValueError, match="Scalar coverage contribution"):
        replay.independent_coverage_check(pp, ss, exposed, rows)
    with pytest.raises(ValueError, match="four disjoint subsets"):
        replay.independent_coverage_check(pp, ss, exposed, rows[:-1])


def test_empty_exposure_preserves_undefined_means() -> None:
    errors, covered = np.zeros(2), np.array([True, False])
    exposed = np.array([False, False])
    rows = replay.coverage_rows((errors, covered), (errors, covered), exposed)
    assert all(row["contribution"] is None and row["subset_mean"] is None for row in rows)
    assert (
        replay.independent_coverage_check((errors, covered), (errors, covered), exposed, rows) == 0
    )
    rows[0]["contribution"] = 0.0
    with pytest.raises(ValueError, match="must remain undefined"):
        replay.independent_coverage_check((errors, covered), (errors, covered), exposed, rows)


def test_predictors_preserve_conditional_transport_product_and_median_fill() -> None:
    source = np.array([[1.0, 0.0], [2.0, 4.0], [3.0, 8.0], [4.0, 12.0]])
    plan = np.diag([0.25, 0.25, 0.25, 0.0])
    transport, product, median, covered = replay.predictors(plan, source)
    np.testing.assert_array_equal(covered, [True, True, True, False])
    np.testing.assert_array_equal(transport, [[1, 0], [2, 4], [3, 8], [2.5, 6]])
    np.testing.assert_array_equal(product, [[2, 4], [2, 4], [2, 4], [2.5, 6]])
    np.testing.assert_array_equal(median, np.broadcast_to([2.5, 6], source.shape))
    with pytest.raises(ValueError, match="mass or capacity"):
        replay.predictors(plan * 2, source)


def test_only_reviewed_nonexecuted_history_is_separated_from_numerical_inputs() -> None:
    original = {
        "data/raw/sample.h5": "raw",
        "runs/research/dlpfc_cross_section_path_intervention_001/protocol.md": "history",
    }
    scientific, metadata = replay.numerical_bindings(original)
    assert scientific == {"data/raw/sample.h5": "raw"}
    assert list(metadata.values()) == ["history"]
    with pytest.raises(ValueError, match="Unreviewed non-numerical"):
        replay.numerical_bindings({"runs/research/unreviewed/protocol.md": "unknown"})


def test_relocated_producer_identity_is_metadata_without_weakening_input_checks() -> None:
    source = "code/scripts/frozen/dlpfc_cross_section_path_intervention/run_path_intervention.py"
    plan = "runs/research/dlpfc_cross_section_path_intervention_001/predictions/Br8100_pp/plans.npz"
    scientific, metadata = replay.numerical_bindings({source: "source_sha", plan: "plan_sha"})
    assert scientific == {plan: "plan_sha"}
    assert metadata == {source: "source_sha"}
    with pytest.raises(ValueError, match="Unreviewed non-numerical"):
        replay.numerical_bindings({source.replace("run_path_intervention", "unreviewed"): "x"})
