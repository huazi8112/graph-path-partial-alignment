"""Analytic references for affine invariance, ridge and low-rank fallback."""

import numpy as np
import pytest

from paper2_alignment.lac_ot import build_cost, covariance_patches, fit


def test_affine_invariance_under_fixed_membership() -> None:
    points = np.array([[0, 0], [1, 0], [0, 1], [2, 1], [-0.3, 1.7], [-0.7, -0.2]])
    target = points @ np.array([[2, 1], [0, 0.5]]) + [6, -3]
    perm = np.array([4, 0, 3, 1, 5, 2])
    design = build_cost(
        points, target[perm], np.ones((6, 6)), neighbors=5, ridge=0, min_ratio=1e-4, weight=0.5
    )
    assert design.eligibility.all()
    assert design.geometry[perm, np.arange(6)] == pytest.approx(np.zeros(6), abs=1e-26)


def test_ridge_bound_and_strict_affine_counterexample() -> None:
    points = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    target = points * [2, 1]
    x = covariance_patches(points, 4, 0.02, 1e-4)
    y = covariance_patches(target, 4, 0.02, 1e-4)
    ideal = covariance_patches(target, 4, 0, 1e-4)
    length = {}
    for k in (1, 3):
        j = list(y.members[0]).index(k)
        length[k] = y.distances[0, 0, j]
        raw = ideal.distances[0, 0, j]
        assert raw / np.sqrt(1 + y.eta[0]) - 1e-14 <= length[k] <= raw + 1e-14
    assert length[1] != pytest.approx(length[3])
    assert x.distances[0, 0, 1] == pytest.approx(x.distances[0, 0, 3])


def test_low_rank_retains_expression_edges_and_exact_mass() -> None:
    x = np.column_stack((np.arange(6, dtype=float), np.zeros(6)))
    cost = np.arange(36, dtype=float).reshape(6, 6)
    design = build_cost(x, x, cost, neighbors=5, ridge=1e-5, min_ratio=1e-4, weight=0.5)
    assert not design.eligibility.any()
    assert np.array_equal(design.cost, cost)
    a = np.full(6, 1 / 6)
    result = fit(x, x, x, x, a, a, 0.5, neighbors=5, ridge=1e-5, min_ratio=1e-4, weight=0.5)
    assert result.plan.sum() == pytest.approx(0.5)
    assert result.objective == pytest.approx(0)
    assert result.dual_bound == pytest.approx(0)
