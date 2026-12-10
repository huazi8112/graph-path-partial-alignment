"""Analytic checks for empty plans, entropy, spread and normalized plan change."""

import numpy as np
import pytest

from score_p11_real_alignment import (
    CLASSES,
    directional_diagnostics,
    normalized_plan_change,
    regional_score,
)


def test_empty_conditional_metrics_are_undefined() -> None:
    x = np.column_stack((np.arange(6), np.zeros(6))).astype(float)
    result = directional_diagnostics(np.zeros((6, 6)), x, x)
    for key in (
        "barycentric_continuity",
        "weighted_spatial_spread",
        "normalized_conditional_entropy",
    ):
        assert result[key] is None
    assert result["evaluated_root_fraction"] == 0
    change = normalized_plan_change(np.zeros((6, 6)), np.eye(6) / 6)
    assert change["joint_tv"] is None


def test_hard_identity_and_product_have_distinct_diagnostics() -> None:
    x = np.column_stack((np.arange(6), np.zeros(6))).astype(float)
    identity = directional_diagnostics(np.eye(6) / 6, x, x)
    product = directional_diagnostics(np.full((6, 6), 1 / 36), x, x)
    assert identity["weighted_spatial_spread"] == 0
    assert identity["normalized_conditional_entropy"] == 0
    assert identity["evaluated_edge_fraction"] == 1
    assert product["normalized_conditional_entropy"] == pytest.approx(1)
    assert product["weighted_spatial_spread"] > 0
    assert product["barycentric_continuity"] == pytest.approx(0, abs=1e-28)
    assert identity["barycentric_continuity"] > 0


def test_total_variation_keeps_mass_separate() -> None:
    a = np.eye(6) / 6
    assert normalized_plan_change(a, 0.75 * a)["joint_tv"] == pytest.approx(0)
    b = np.roll(a, 1, axis=1)
    change = normalized_plan_change(a, b)
    assert change["joint_tv"] == pytest.approx(1)
    assert change["source_tv"] == pytest.approx(0)
    assert change["target_tv"] == pytest.approx(0)


def test_regional_zero_retains_capacity_and_has_no_agreement_mass() -> None:
    n = len(CLASSES)
    capacities = np.full(n, 1 / n)
    score = regional_score(np.zeros((n, n)), np.eye(n), np.eye(n), capacities, capacities)
    for key in ("mass", "u", "u_ceiling", "u_gap", "t", "t_ceiling", "t_gap"):
        assert score[key] == 0
    for layer in score["class"].values():
        assert layer["source_untransported"] == pytest.approx(1 / n)
        assert layer["target_untransported"] == pytest.approx(1 / n)
        assert layer["same_layer"] == 0
