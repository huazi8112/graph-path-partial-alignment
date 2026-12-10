import numpy as np

from paper2_alignment.evaluation import score_identity
from paper2_alignment.experiment_controls import (
    make_initial_plans,
    make_relation_controls,
    select_start,
)
from paper2_alignment.partial_transport import feasibility


def test_controls_preserve_declared_properties_without_mutating_inputs() -> None:
    rng = np.random.default_rng(7)
    a, b = rng.random((6, 6)), rng.random((5, 5))
    originals = a.copy(), b.copy()
    controls, orders = make_relation_controls(a, b, rng.random((6, 2)), rng.random((5, 2)), 33)
    shuffled_pair = controls["shuffled"]
    symmetric_pair = controls["symmetric"]
    neighborhood_pair = controls["neighborhood"]
    assert (
        shuffled_pair is not None and symmetric_pair is not None and neighborhood_pair is not None
    )
    for index, side in enumerate(["source", "target"]):
        matrix = originals[index]
        shuffled = shuffled_pair[index]
        order = orders[side + "_order"]
        np.testing.assert_array_equal(shuffled, matrix[np.ix_(order, order)])
        np.testing.assert_allclose(np.sort(shuffled.sum(0)), np.sort(matrix.sum(0)))
        np.testing.assert_allclose(np.sort(shuffled.sum(1)), np.sort(matrix.sum(1)))
        np.testing.assert_array_equal(np.sort(shuffled.ravel()), np.sort(matrix.ravel()))
        symmetric = symmetric_pair[index]
        np.testing.assert_array_equal(symmetric, symmetric.T)
        neighborhood = neighborhood_pair[index]
        np.testing.assert_array_equal(neighborhood, neighborhood.T)
        np.testing.assert_array_equal(np.diag(neighborhood), 0)
    np.testing.assert_array_equal(a, originals[0])
    np.testing.assert_array_equal(b, originals[1])
    assert controls["none"] is None


def test_initial_pool_is_reproducible_feasible_and_seed_sensitive() -> None:
    a, b, mass = np.array([0.2, 0.3, 0.5]), np.array([0.4, 0.6]), 0.7
    pool = make_initial_plans(a, b, mass, 51)
    repeat = make_initial_plans(a, b, mass, 51)
    other = make_initial_plans(a, b, mass, 52)
    assert len(pool) == 3
    for name, plan in pool.items():
        assert max(feasibility(plan, a, b, mass).values()) < 1e-9
        np.testing.assert_array_equal(plan, repeat[name])
    assert any(not np.allclose(pool[name], other[name]) for name in pool)


def test_selection_uses_own_objective_and_rejects_infeasible_outputs() -> None:
    records = [
        {"start": "truth_best", "feasible": True, "objective": 2.0, "truth_score": 1.0},
        {"start": "objective_best", "feasible": True, "objective": 1.0, "truth_score": 0.2},
        {"start": "invalid", "feasible": False, "objective": 0.0, "truth_score": 1.0},
    ]
    selected = select_start(records)
    assert selected is not None and selected["start"] == "objective_best"
    assert select_start([records[-1], {"feasible": True, "objective": float("nan")}]) is None


def test_identity_score_respects_target_order_and_unshared_rejection() -> None:
    a = b = np.full(3, 0.25)
    plan = np.array([[0, 0.25, 0], [0.25, 0, 0], [0, 0, 0]])
    score = score_identity(plan, np.array([10, 20, 30]), np.array([20, 10, 40]), a, b)
    assert score["correct_identity_mass_fraction"] == 1
    assert score["source_shared_mass_recall"] == score["target_shared_mass_recall"] == 1
    assert score["source_nonshared_mass_rejection"] == score["target_nonshared_mass_rejection"] == 1
