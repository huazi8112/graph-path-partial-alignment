"""Independent scalar references for held-out regional transport scoring."""

from __future__ import annotations

import numpy as np
import pytest

from run_br5595_regional_validation import _region_scores


def test_regional_score_uses_transport_mass_and_original_capacities() -> None:
    plan = np.array([[0.25, 0.125], [0.125, 0.25]])
    labels = np.array([0, 1])
    result = _region_scores(plan, labels, labels, 2, 0.75)
    assert result["same_region_mass"] == 0.5
    assert result["same_region_fraction"] == pytest.approx(2 / 3)
    assert result["balanced_regional_recovery"] == 0.5
    assert result["same_marginal_independent_fraction"] == 0.5
    assert result["marginal_mismatch_mass"] == 0
    assert result["pairing_gap_mass"] == 0.25


def test_unknown_labels_are_retained_outside_known_class_score() -> None:
    plan = np.array([[0.375, 0], [0, 0.375]])
    result = _region_scores(plan, np.array([0, 2]), np.array([0, 1]), 2, 0.75)
    assert result["same_region_fraction"] == 0.5
    assert result["unknown_label_mass"] == 0.375
    assert result["balanced_regional_recovery"] is None
    assert result["pairing_gap_mass"] is None
    assert np.asarray(result["class_table"]).shape == (3, 3)
