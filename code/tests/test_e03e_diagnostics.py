"""P04E诊断的独立小型数学参照；不读取科研实验输出。"""

from __future__ import annotations

import numpy as np
import pytest

from paper2_alignment.e03e_diagnostics import (
    classify_segment,
    direct_structure_gradient,
    independent_fw_oracle,
    segment_coefficients,
)
from paper2_alignment.objective import AlignmentObjective


def test_direct_gradient_matches_four_sum_and_finite_difference() -> None:
    rng = np.random.default_rng(91001)
    source, target = rng.normal(size=(3, 3)), rng.normal(size=(2, 2))
    plan = rng.uniform(0.01, 0.1, size=(3, 2))
    value, gradient = direct_structure_gradient(plan, source, target)
    expected = sum(
        (source[i, k] - target[j, ell]) ** 2 * plan[i, j] * plan[k, ell]
        for i in range(3)
        for k in range(3)
        for j in range(2)
        for ell in range(2)
    )
    assert value == pytest.approx(expected, abs=1e-12)
    for index in np.ndindex(plan.shape):
        plus, minus = plan.copy(), plan.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        derivative = (
            direct_structure_gradient(plus, source, target)[0]
            - direct_structure_gradient(minus, source, target)[0]
        ) / 2e-6
        assert gradient[index] == pytest.approx(derivative, abs=1e-8)


def test_component_polynomial_matches_production_and_signed_direction() -> None:
    rng = np.random.default_rng(91003)
    pair = {
        "mass": np.array(0.5),
        "feature_cost": rng.random((3, 2)),
        "source_geometry": rng.random((3, 3)),
        "target_geometry": rng.random((2, 2)),
    }
    relation = rng.normal(size=(3, 3)), rng.normal(size=(2, 2))
    config = dict(geometry_weight=0.3, communication_weight=0.2)
    plan, reference = rng.random((3, 2)), rng.random((3, 2))
    plan *= 0.5 / plan.sum()
    reference *= 0.5 / reference.sum()
    terms, gradient = segment_coefficients(plan, reference, pair, relation, config)
    objective = AlignmentObjective(
        pair["feature_cost"],
        [
            ("geometry", pair["source_geometry"], pair["target_geometry"], 0.3),
            ("relation", *relation, 0.2),
        ],
        0.5,
    )
    np.testing.assert_allclose(gradient, objective.evaluate(plan)[1], atol=1e-11)
    for t in (0, 0.1, 0.5, 0.9, 1):
        total = terms["total"]
        prediction = total["a"] + total["b"] * t + total["c"] * t * t
        assert prediction == pytest.approx(
            objective.evaluate((1 - t) * plan + t * reference)[0], abs=1e-11
        )


@pytest.mark.parametrize(
    "b,c,category",
    [
        (1.0, -2.0, "lower_reference_with_uphill_barrier"),
        (0.0, -1.0, "lower_reference_near_flat_negative_curvature"),
        (-1.0, 0.0, "lower_reference_first_order_descent"),
        (1.0, 0.0, "reference_has_higher_objective"),
        (0.0, 0.0, "reference_objective_tied"),
    ],
)
def test_exact_quadratic_categories(b: float, c: float, category: str) -> None:
    result = classify_segment(3.0, b, c, 1e-10)
    assert result["path_category"] == category
    if category == "lower_reference_with_uphill_barrier":
        assert result["peak_t"] == pytest.approx(0.25)
        assert result["barrier_height"] == pytest.approx(0.125)
        assert result["below_selected_after_t"] == pytest.approx(0.5)


def test_independent_lp_matches_hand_solution_and_known_stationary_plan() -> None:
    a, b = np.array([0.3, 0.2]), np.array([0.2, 0.3])
    plan = np.full((2, 2), 0.1)
    cost = np.array([[0.0, 4.0], [3.0, 1.0]])
    result = independent_fw_oracle(plan, cost, a, b, 0.4, 1e-10)
    expected = np.array([[0.2, 0.0], [0.0, 0.2]])
    np.testing.assert_allclose(result["oracle_plan"], expected, atol=1e-10)
    assert result["linear_minimum"] == pytest.approx(0.2)
    assert result["gap"] == pytest.approx(0.6)
    stopped = independent_fw_oracle(expected, cost, a, b, 0.4, 1e-10)
    assert stopped["gap"] < 1e-12


def test_invalid_math_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        classify_segment(0, 0, 0, 0)
    with pytest.raises(ValueError):
        direct_structure_gradient(np.ones((2, 3)), np.ones((2, 2)), np.ones((2, 2)))
