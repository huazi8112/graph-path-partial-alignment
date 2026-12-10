"""Independent scale and feasibility checks for the frozen E03-C pilot."""

from __future__ import annotations

import numpy as np
import pytest

from paper2_alignment.e03c_controls import (
    angular_initial_plans,
    circle_coordinates,
    reference_scaled_pair,
    validation_pair,
)
from paper2_alignment.mechanism_controls import make_mechanism_pair, normalize_relation_pair
from paper2_alignment.objective import AlignmentObjective, structure_value_gradient
from paper2_alignment.partial_transport import feasibility


def test_weight_compensation_restores_objective_and_gradient() -> None:
    rng = np.random.default_rng(1801)
    a, b = rng.normal(size=(3, 3)), rng.normal(size=(2, 2))
    plan = rng.uniform(0.01, 0.05, size=(3, 2))
    mass = float(plan.sum())
    feature = rng.random((3, 2))
    aa, bb, rms = normalize_relation_pair(a, b)
    original = AlignmentObjective(feature, [("relation", a, b, 0.2)], mass)
    compensated = AlignmentObjective(feature, [("relation", aa, bb, 0.2 * rms**2)], mass)
    value, gradient, _ = original.evaluate(plan)
    other, derivative, _ = compensated.evaluate(plan)
    assert abs(value - other) < 1e-11
    np.testing.assert_allclose(gradient, derivative, rtol=1e-11, atol=1e-11)
    direct = sum(
        (a[i, k] - b[j, ell]) ** 2 * plan[i, j] * plan[k, ell]
        for i in range(3)
        for k in range(3)
        for j in range(2)
        for ell in range(2)
    )
    assert abs(structure_value_gradient(plan, a, b)[0] - direct) < 1e-12


def test_reference_scaling_preserves_reference_energy_and_cross_side_ratio() -> None:
    a, b = np.array([[0.0, 1.0], [2.0, 0.0]]), np.full((3, 3), 3.0)
    aa, bb, factor = reference_scaled_pair(a, b, 0.25)
    _, _, rms = normalize_relation_pair(aa, bb)
    assert abs(rms - 0.25) < 1e-12
    assert bb[0, 0] / aa[0, 1] == pytest.approx(3)
    assert aa[1, 0] == pytest.approx(2 * factor)
    with pytest.raises(ValueError):
        reference_scaled_pair(np.zeros((2, 2)), np.zeros((2, 2)), 0.25)
    with pytest.raises(ValueError):
        reference_scaled_pair(a, b, 0.0)


def test_coordinate_only_pool_is_feasible_and_can_cover_exact_circle_truth() -> None:
    pair = make_mechanism_pair(1801, "conserved")
    plans, metadata = angular_initial_plans(
        pair["source_coordinates"],
        pair["target_coordinates"],
        pair["source_mass"],
        pair["target_mass"],
        float(pair["mass"]),
        12,
    )
    assert len(plans) == metadata["linear_oracle_calls"] == 24
    correct = pair["source_ids"][:, None] == pair["target_ids"][None, :]
    for plan in plans.values():
        assert (
            max(
                feasibility(
                    plan, pair["source_mass"], pair["target_mass"], float(pair["mass"])
                ).values()
            )
            < 1e-10
        )
    assert max(float(plan[correct].sum()) for plan in plans.values()) == pytest.approx(
        float(pair["mass"]), abs=1e-10
    )
    assert (
        max(metadata["source_circle_fit_residual"], metadata["target_circle_fit_residual"]) < 1e-12
    )


def test_degenerate_coordinate_and_mass_inputs_fail_explicitly() -> None:
    with pytest.raises(ValueError):
        circle_coordinates(np.zeros((4, 2)))
    pair = make_mechanism_pair(1801, "conserved")
    with pytest.raises(ValueError):
        angular_initial_plans(
            pair["source_coordinates"],
            pair["target_coordinates"],
            pair["source_mass"],
            pair["target_mass"],
            -0.1,
            12,
        )


def test_reserved_generator_is_reproducible_and_has_direction_absent_boundary() -> None:
    config = {
        "validation_reference_count": 16,
        "potential_noise": 0.01,
        "contrast": 0.35,
        "bandwidth": 0.8,
        "angle_jitter": 0.025,
        "radial_jitter": 0.015,
    }
    a, b = validation_pair(1801, "conserved", config), validation_pair(1801, "conserved", config)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert np.max(np.abs(a["source_relation"] - a["source_relation"].T)) > 1e-3
    absent = validation_pair(1801, "absent", config)
    np.testing.assert_allclose(absent["source_relation"], absent["source_relation"].T, atol=1e-12)
    np.testing.assert_allclose(absent["target_relation"], absent["target_relation"].T, atol=1e-12)
