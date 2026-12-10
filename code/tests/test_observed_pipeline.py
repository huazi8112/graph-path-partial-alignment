"""Independent references for fixed-m GW and graph restrictions."""

from __future__ import annotations

import numpy as np
import pytest

from paper2_alignment.observation_model import SliceObservation
from paper2_alignment.observed_graph import angular_regions, region_distances, weighted_graph
from paper2_alignment.observed_pgw import (
    decode_all,
    feasible,
    hard_plans,
    hard_scores,
    objective,
    plan_matrix,
    solve_starts,
)


def observation() -> SliceObservation:
    """Small public-only annulus; fields are uncalibrated observed features."""
    theta = np.arange(60) * (2 * np.pi / 60)
    xy = np.column_stack([np.cos(theta), np.sin(theta)])
    features = np.column_stack([xy, np.sin(2 * theta)])
    return SliceObservation(xy, features, (0, 10, 20, 30, 40, 50), np.ones(6) / 6, 4 / 6)


def test_objective_powers_and_partial_mass_independent_loop() -> None:
    cx = np.array([[0.0, 4.0], [4.0, 0.0]])
    cy = np.array([[0.0, 9.0], [9.0, 0.0]])
    plan = np.diag([0.25, 0.25])
    expected = (
        sum(
            (cx[i, k] - cy[j, ell]) ** 2 * plan[i, j] * plan[k, ell]
            for i in range(2)
            for j in range(2)
            for k in range(2)
            for ell in range(2)
        )
        / 0.5**2
    )
    assert objective(cx, cy, plan, 0.5) == expected == 12.5


def test_candidate_count_and_all_tie_decodes() -> None:
    assert len(hard_plans(4, 4)) == 24
    candidates = hard_plans(6, 6)
    assert len(candidates) == len(set(candidates)) == 5400
    assert len(decode_all(np.ones((4, 4)) / 16)) == 24
    p = plan_matrix(((0, 1), (1, 0)), 2, 2, 0.25)
    assert feasible(p, np.ones(2) / 4, np.ones(2) / 4, 0.5)


def test_hard_vector_scores_match_direct_formula() -> None:
    rng = np.random.default_rng(13)
    x, y = rng.random((4, 4)), rng.random((4, 4))
    plans = hard_plans(4, 4)
    vector = hard_scores(x, y, plans)
    direct = [objective(x, y, plan_matrix(p, 4, 4, 1 / 6), 4 / 6) for p in plans]
    np.testing.assert_allclose(vector, direct, rtol=1e-14, atol=1e-14)


def test_regional_solver_keeps_original_capacities() -> None:
    x = np.array(
        [[0.0, 1.0, 4.0, 9.0], [1.0, 0.0, 1.0, 4.0], [4.0, 1.0, 0.0, 1.0], [9.0, 4.0, 1.0, 0.0]]
    )
    p = np.ones(4) / 6
    records = solve_starts(x, x, p, p, 4 / 6, 2)
    for record in records:
        plan = np.asarray(record["plan"])
        assert feasible(plan, p, p, 4 / 6)
        np.testing.assert_allclose(plan.sum(1), p, atol=1e-12)
    assert records[1]["objective"] == pytest.approx(0, abs=1e-12)


def test_graph_seam_filters_parent_without_rebuild() -> None:
    obs = observation()
    graph = weighted_graph(obs, "ambient")
    full, _, _ = region_distances(obs, graph)
    regions = angular_regions(obs)
    assert len(regions) == 6
    assert sum(len(hard_plans(4, 4)) for _ in range(36)) == 864
    for region in regions:
        distance, support, stats = region_distances(obs, graph, region)
        assert distance.shape == (4, 4) and stats["edges"] <= len(graph.weights)
        assert np.all(distance >= full[np.ix_(support, support)] - 1e-12)
    seam = next(r for r in regions if r.order[0] > r.order[-1])
    assert region_distances(obs, graph, seam)[2]["components"] == 1


def test_raw_metric_failure() -> None:
    obs = observation()
    with pytest.raises(ValueError, match="rank-deficient"):
        weighted_graph(obs, "learned", np.zeros((60, 2, 2)))
