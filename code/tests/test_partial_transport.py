import numpy as np
import pytest
from scipy.optimize import linprog  # type: ignore[import-untyped]

from paper2_alignment.objective import AlignmentObjective
from paper2_alignment.partial_transport import solve_partial


def test_linear_case_matches_independent_linear_program() -> None:
    cost = np.array([[0.1, 3, 2], [2, 0.2, 0.4]])
    a, b, mass = np.array([0.4, 0.6]), np.array([0.3, 0.3, 0.4]), 0.7
    objective = AlignmentObjective(cost, [], mass)
    result = solve_partial(objective, a, b)
    capacity = np.vstack([np.kron(np.eye(2), np.ones((1, 3))), np.tile(np.eye(3), (1, 2))])
    reference = linprog(
        cost.ravel(),
        A_ub=capacity,
        b_ub=np.r_[a, b],
        A_eq=np.ones((1, 6)),
        b_eq=[mass],
        bounds=(0, None),
        method="highs",
    )
    assert reference.success
    assert result["feasible"] and result["converged"]
    assert np.isclose(result["objective"], reference.fun / mass, atol=1e-9)


def test_directed_nonlinear_objective_is_feasible_and_nonincreasing() -> None:
    rng = np.random.default_rng(42)
    obj = AlignmentObjective(
        rng.random((5, 4)), [("k", rng.random((5, 5)), rng.random((4, 4)), 0.2)], 0.6
    )
    result = solve_partial(obj, np.ones(5) / 5, np.ones(4) / 4, max_iterations=20)
    values = [h["objective"] for h in result["history"]] + [result["objective"]]
    assert result["feasible"]
    assert np.all(np.diff(values) <= 1e-10)


def test_zero_capacity_row_receives_no_mass() -> None:
    obj = AlignmentObjective(np.array([[0.0, 0.0], [1.0, 2.0]]), [], 0.5)
    result = solve_partial(obj, [0, 1], [0.5, 0.5])
    assert np.max(np.abs(result["plan"][0])) < 1e-10


@pytest.mark.parametrize("mass", [0, -0.1, float("nan")])
def test_invalid_mass_is_rejected(mass: float) -> None:
    with pytest.raises(ValueError):
        AlignmentObjective(np.ones((2, 2)), [], mass)


def test_excess_mass_is_rejected() -> None:
    obj = AlignmentObjective(np.ones((2, 2)), [], 1.1)
    with pytest.raises(ValueError):
        solve_partial(obj, [0.5, 0.5], [0.5, 0.5])


def test_nonfinite_cost_is_rejected() -> None:
    with pytest.raises(ValueError):
        AlignmentObjective(np.array([[np.nan]]), [], 1)


def test_constant_cost_preserves_requested_partial_mass() -> None:
    objective = AlignmentObjective(np.zeros((3, 3)), [], 0.4)
    result = solve_partial(objective, np.ones(3) / 3, np.ones(3) / 3)
    assert result["feasible"] and result["converged"]
    assert abs(result["plan"].sum() - 0.4) < 1e-10
