"""Finite controls for the frozen LAC cost and its lazy assignment solver."""

from dataclasses import replace
from itertools import combinations, permutations

import numpy as np
import pytest

from paper2_alignment.dense_lac_reference import dense_lac_cost
from paper2_alignment.lac_ot import build_cost, covariance_patches
from paper2_alignment.lazy_lac import (
    fixed_cardinality_assignment,
    lac_assignment_lower_bound,
    lazy_lac_assignment,
    permuted_edge_vectors,
    queried_geometry_costs,
    rooted_edge_vectors,
)
from paper2_alignment.local_geometry_ot import Array, Neighborhoods, geometry_costs


def _all_hard_values(cost: Array, q: int) -> list[float]:
    n, m = cost.shape
    return [
        sum(float(cost[i, j]) for i, j in zip(rows, columns))
        for rows in combinations(range(n), q)
        for columns in permutations(range(m), q)
    ]


def test_compiled_dense_matches_frozen_lac_cost_on_rectangular_input() -> None:
    rng = np.random.default_rng(17093)
    source = rng.normal(size=(7, 2))
    target = rng.normal(size=(9, 2)) @ np.array([[3.0, 0.3], [0.0, 0.7]])
    expression = rng.uniform(0.0, 1.0, size=(7, 9))
    frozen = build_cost(
        source, target, expression, neighbors=5, ridge=1e-5, min_ratio=1e-4, weight=0.5
    )
    dense = dense_lac_cost(frozen.source, frozen.target, expression, 0.5)
    np.testing.assert_allclose(dense, frozen.cost, rtol=2e-15, atol=2e-15)


def test_dense_preserves_spectral_fallback_and_expression_at_zero_weight() -> None:
    rng = np.random.default_rng(2568)
    source = covariance_patches(rng.normal(size=(5, 2)), 3, 1e-5, 1e-4)
    target = covariance_patches(rng.normal(size=(6, 2)), 3, 1e-5, 1e-4)
    source = replace(source, eta=np.where(np.arange(5) == 2, np.inf, source.eta))
    target = replace(target, eta=np.where(np.arange(6) == 4, np.inf, target.eta))
    expression = rng.uniform(0.0, 1.0, size=(5, 6))
    _, frozen_geometry = geometry_costs(
        Neighborhoods(source.members, source.distances),
        Neighborhoods(target.members, target.distances),
    )
    eligible = source.valid[:, None] & target.valid[None, :]
    dense = dense_lac_cost(source, target, expression, 1.0)
    np.testing.assert_array_equal(dense[~eligible], expression[~eligible])
    np.testing.assert_allclose(dense[eligible], frozen_geometry[eligible], atol=2e-15, rtol=2e-15)
    zero = dense_lac_cost(source, target, expression, 0.0)
    np.testing.assert_array_equal(zero, expression)
    assert not np.shares_memory(zero, expression)


def test_assignment_matches_exhaustive_fixed_budgets() -> None:
    cost = np.array([[2.0, 0.0, 7.0, 3.0], [6.0, 9.0, 2.0, 7.0], [5.0, 1.0, 5.0, 4.0]])
    for q in (0, 1, 2, 3):
        rows, cols = fixed_cardinality_assignment(cost, q)
        assert len(set(rows)) == len(set(cols)) == q
        assert float(cost[rows, cols].sum()) == min(_all_hard_values(cost, q))


def test_queried_geometry_agrees_with_frozen_pair_costs() -> None:
    rng = np.random.default_rng(839619)
    source = covariance_patches(rng.normal(size=(6, 2)), 5, 1e-5, 1e-4)
    target = covariance_patches(rng.normal(size=(7, 2)), 5, 1e-5, 1e-4)
    rows = np.array([1, 2, 1, 0, 5], dtype=np.int64)
    columns = np.array([2, 0, 1, 3, 6], dtype=np.int64)
    target_permutations = permuted_edge_vectors(target.distances)
    np.testing.assert_array_equal(target_permutations[0], rooted_edge_vectors(target.distances))
    observed = queried_geometry_costs(
        rooted_edge_vectors(source.distances), target_permutations, rows, columns
    )
    _, frozen = geometry_costs(
        Neighborhoods(source.members, source.distances),
        Neighborhoods(target.members, target.distances),
    )
    np.testing.assert_allclose(observed, frozen[rows, columns], rtol=2e-15, atol=2e-15)


@pytest.mark.parametrize("grouped", [False, True])
def test_lazy_objective_matches_exhaustive_hard_optimum_with_gates(grouped: bool) -> None:
    rng = np.random.default_rng(519266)
    source = covariance_patches(rng.normal(size=(4, 2)), 3, 1e-5, 1e-4)
    target = covariance_patches(rng.normal(size=(5, 2)), 3, 1e-5, 1e-4)
    source = replace(source, eta=np.where(np.arange(4) == 0, np.inf, source.eta))
    target = replace(target, eta=np.where(np.arange(5) == 2, np.inf, target.eta))
    expression = rng.uniform(0.0, 0.06, size=(4, 5))
    weight = 0.5
    dense = dense_lac_cost(source, target, expression, weight)
    lower, observed_gate, guard = lac_assignment_lower_bound(
        source, target, expression, weight, grouped=grouped
    )
    eligible = source.valid[:, None] & target.valid[None, :]
    np.testing.assert_array_equal(observed_gate, eligible)
    assert np.isfinite(guard) and guard >= 0
    assert np.all(lower <= dense + 2e-15)
    np.testing.assert_array_equal(lower[~eligible], expression[~eligible])

    for q in (1, 2, 3, 4):
        candidate = lazy_lac_assignment(source, target, expression, weight, q, grouped=grouped)
        expected = min(_all_hard_values(dense, q))
        assert len(set(candidate.rows)) == len(set(candidate.columns)) == q
        assert candidate.objective == pytest.approx(expected, abs=2e-14)
        assert float(dense[candidate.rows, candidate.columns].sum()) == pytest.approx(
            expected, abs=2e-14
        )
        assert candidate.initial_lower_objective <= candidate.objective + 2e-14
        assert candidate.lower_objective <= candidate.objective + 2e-14


def test_lazy_handles_tied_optima_and_all_fallback_edges() -> None:
    source = covariance_patches(np.column_stack((np.arange(4), np.zeros(4))), 3, 1e-5, 1e-4)
    target = covariance_patches(np.column_stack((np.arange(5), np.zeros(5))), 3, 1e-5, 1e-4)
    assert not source.valid.any() and not target.valid.any()
    expression = np.full((4, 5), 0.25)
    candidate = lazy_lac_assignment(source, target, expression, 1.0, 3)
    assert candidate.objective == candidate.lower_objective == 0.75
    assert candidate.eligible_edges == candidate.full_evaluations == 0
    assert len(set(candidate.rows)) == len(set(candidate.columns)) == 3


def test_zero_budget_and_forced_full_evaluation_are_exact() -> None:
    rng = np.random.default_rng(5071)
    source = covariance_patches(rng.normal(size=(4, 2)), 3, 1e-5, 1e-4)
    target = covariance_patches(rng.normal(size=(5, 2)), 3, 1e-5, 1e-4)
    expression = rng.uniform(0.0, 0.1, size=(4, 5))
    assert source.valid.all() and target.valid.all()
    empty = lazy_lac_assignment(source, target, expression, 0.5, 0)
    assert empty.objective == empty.full_evaluations == empty.solves == 0
    assert not empty.pairs

    cost = dense_lac_cost(source, target, expression, 0.5)
    candidate = lazy_lac_assignment(source, target, expression, 0.5, 3, max_passes=0)
    assert candidate.fallback
    assert candidate.fallback_edges == candidate.full_evaluations == cost.size
    assert candidate.solves == 2
    assert candidate.objective == pytest.approx(min(_all_hard_values(cost, 3)), abs=2e-14)
