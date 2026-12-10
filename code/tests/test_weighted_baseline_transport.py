"""Independent tiny checks for supplied-mass, fractional-capacity baselines."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog  # type: ignore[import-untyped]

import paper2_alignment.weighted_baseline_transport as weighted
from paper2_alignment.weighted_baseline_transport import fit_weighted_baseline, partial_transport

ROOT = Path(__file__).resolve().parents[2]
CFG = {
    "baseline_iteration_limit": 250,
    "inner_emd_iteration_limit": 1_000_000,
    "baseline_tolerance": 1e-10,
    "feasibility_tolerance": 1e-8,
    "lp_duality_gap_tolerance": 1e-8,
    "stationarity_tolerance": 1e-8,
}


@pytest.mark.parametrize("offset", [0.0, -2.0])
def test_fractional_partial_linear_program_has_hand_computed_dual_bound(offset: float) -> None:
    # Diagonal capacity is .7; the remaining .05 must use cost 3.
    cost = np.array([[0.0, 3.0], [1.0, 0.0]]) + offset
    result = partial_transport(cost, np.array([0.6, 0.4]), np.array([0.3, 0.7]), 0.75, ROOT, CFG)
    expected = 0.15 + offset * 0.75
    assert result["objective"] == pytest.approx(expected, abs=1e-12)
    assert result["certificate"]["dual_bound"] == pytest.approx(expected, abs=1e-12)
    assert result["plan"].sum() == pytest.approx(0.75, abs=1e-12)
    assert result["certificate"]["dummy_to_dummy_mass"] <= 1e-12


def test_full_capacity_boundary_and_frozen_mass_roundoff_policy() -> None:
    cost = np.array([[0.0, 3.0], [1.0, 0.0]])
    a, b = np.array([0.6, 0.4]), np.array([0.3, 0.7])
    result = partial_transport(cost, a, b, 1.0, ROOT, CFG)
    assert result["objective"] == pytest.approx(0.9)
    assert np.allclose(result["plan"].sum(1), a, atol=1e-12, rtol=0)
    assert np.allclose(result["plan"].sum(0), b, atol=1e-12, rtol=0)
    near = partial_transport(cost, a, b, 1 + 5e-13, ROOT, CFG)
    assert near["effective_mass"] == 1.0
    assert near["mass_roundoff_difference"] == pytest.approx(5e-13, abs=1e-16)
    with pytest.raises(ValueError, match="exceeds"):
        partial_transport(cost, a, b, 1 + 2e-12, ROOT, CFG)


@pytest.mark.parametrize(
    "method",
    [
        "expression_ot",
        "gw",
        "partial_fgw_025",
        "partial_fgw_050",
        "partial_fgw_075",
        pytest.param("paste2_common", marks=pytest.mark.paste2),
    ],
)
def test_weighted_permutation_zero_objective_inward_start_and_source_bindings(method: str) -> None:
    # Ground-truth data are only a mathematical unit fixture, never a real run.
    x = np.array([0.0, 1.0, 3.0])
    permutation = np.array([2, 0, 1])
    y = x[permutation]
    a = np.array([0.2, 0.3, 0.5])
    b = a[permutation]
    expected = np.zeros((3, 3))
    expected[np.arange(3), np.argsort(permutation)] = a
    expression = (x[:, None] - y[None, :]) ** 2
    dx, dy = np.abs(x[:, None] - x[None, :]), np.abs(y[:, None] - y[None, :])
    ot = importlib.import_module("ot")
    original_emd, original_cg = ot.optim.emd, ot.optim.partial_cg
    result = fit_weighted_baseline(
        method,
        expression,
        dx,
        dy,
        a,
        b,
        1.0,
        {"known_fixture": expected, "product": np.outer(a, b)},
        CFG,
        ROOT,
    )
    assert result["objective"] == pytest.approx(0.0, abs=2e-12)
    assert result["residual"] <= 1e-8
    assert result["fw_gap"] <= 1e-8
    assert result["stationarity_pass"]
    assert ot.optim.emd is original_emd and ot.optim.partial_cg is original_cg
    assert result["chosen_incumbent_type"] in ("initial", "native")
    if method != "expression_ot":
        for record in result["starts"]:
            assert record["native_start_inward_fraction"] == 1e-12
            assert record["native_start_mass"] == pytest.approx(1 - 1e-12, abs=3e-16)
            assert record["native_start_residual"] <= 1.001e-12
            assert record["objective_difference"] <= 1e-8
        assert set(result["native_plans"]) == {"known_fixture", "product"}


@pytest.mark.parametrize(
    "method", ["partial_fgw_050", pytest.param("paste2_common", marks=pytest.mark.paste2)]
)
def test_partial_weighted_objective_and_fw_oracle_against_explicit_sums(method: str) -> None:
    e = np.array([[0.0, 1.0], [2.0, 0.1]])
    dx, dy = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0, 2.0], [2.0, 0.0]])
    a, b, mass = np.array([0.4, 0.6]), np.array([0.7, 0.3]), 0.75
    result = fit_weighted_baseline(
        method, e, dx, dy, a, b, mass, {"product": mass * np.outer(a, b)}, CFG, ROOT
    )
    plan = result["plan"]
    geometry = (
        sum(
            (dx[i, k] - dy[j, ell]) ** 2 * plan[i, j] * plan[k, ell]
            for i in range(2)
            for k in range(2)
            for j in range(2)
            for ell in range(2)
        )
        / mass**2
    )
    linear = float(np.sum(e * plan)) / mass
    assert result["expression_component"] == pytest.approx(linear)
    assert result["geometry_component"] == pytest.approx(geometry)
    assert result["objective"] == pytest.approx(0.5 * (linear + geometry))
    gradient = np.array(
        [
            [
                0.5 * e[i, j] / mass
                + sum(
                    (dx[i, k] - dy[j, ell]) ** 2 * plan[k, ell]
                    for k in range(2)
                    for ell in range(2)
                )
                / mass**2
                for j in range(2)
            ]
            for i in range(2)
        ]
    )
    capacities = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]])
    independent = linprog(
        gradient.ravel(),
        A_ub=capacities,
        b_ub=np.r_[a, b],
        A_eq=np.ones((1, 4)),
        b_eq=[mass],
        bounds=(0, None),
        method="highs",
    )
    assert independent.success
    exact_gap = float(np.sum(gradient * plan)) - float(independent.fun)
    assert result["fw_gap"] >= exact_gap - 1e-10
    assert result["fw_gap"] == pytest.approx(exact_gap, abs=1e-8)
    # Selection includes the unperturbed feasible initial incumbent.
    assert result["objective"] <= result["starts"][0]["initial_components"]["objective"]


def test_invalid_inputs_do_not_silently_change_capacity_or_start() -> None:
    e = np.zeros((2, 2))
    a = np.array([0.4, 0.6])
    with pytest.raises(ValueError, match="normalized"):
        partial_transport(e, a * 0.9, a, 0.5, ROOT, CFG)
    with pytest.raises(ValueError, match="Unknown"):
        fit_weighted_baseline("new_algorithm", e, e, e, a, a, 0.5, {}, CFG, ROOT)
    with pytest.raises(ValueError, match="shared start"):
        fit_weighted_baseline("gw", e, e, e, a, a, 0.5, {"bad": np.eye(2)}, CFG, ROOT)
    tiny_negative = np.array([[0.25, -1e-14], [0.0, 0.25 + 1e-14]])
    with pytest.raises(ValueError, match="shared start"):
        fit_weighted_baseline("gw", e, e, e, a, a, 0.5, {"bad": tiny_negative}, CFG, ROOT)


def test_native_start_failures_preserve_arrays_and_continue_without_changing_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def native(*args: object, **kwargs: object) -> tuple[np.ndarray, dict[str, object]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("fixed native failure fixture")
        plan = np.asarray(kwargs["G0"], dtype=float).copy()
        if calls == 2:
            plan[:] = 1.0
        # E=1, distances=0, alpha=.5, native M=.75E.
        return plan, {"partial_fgw_dist": 0.5 * 0.75 * float(plan.sum()), "loss": []}

    original_clone = weighted._clone_function

    def clone(function: object, bindings: dict[str, object]) -> object:
        if getattr(function, "__name__", "") == "partial_fused_gromov_wasserstein":
            return native
        return original_clone(function, bindings)

    monkeypatch.setattr(weighted, "_clone_function", clone)
    a, b = np.array([0.4, 0.6]), np.array([0.7, 0.3])
    initial = 0.75 * np.outer(a, b)
    result = fit_weighted_baseline(
        "partial_fgw_050",
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        a,
        b,
        0.75,
        {name: initial.copy() for name in ("exception", "invalid", "valid")},
        CFG,
        ROOT,
    )
    assert calls == 3
    assert result["native_success_count"] == 1
    assert result["failed_starts"] == ["exception", "invalid"]
    assert result["status"] == "WARNING"
    assert np.array_equal(result["native_plans"]["invalid"], np.ones((2, 2)))
    assert result["starts"][0]["error"] == "fixed native failure fixture"
    assert not result["starts"][1]["native_feasible"]
    assert result["starts"][1]["native_actual_mass"] == 4.0
    assert np.array_equal(initial, 0.75 * np.outer(a, b))


def test_pure_gw_zero_dummy_penalty_cannot_silently_accept_wrong_mass() -> None:
    # Cached POT sets dummy cost to max((1-alpha)*M)*100=0 at alpha=1.
    # On the zero-geometry fixture its tied EMD may return excess real mass.
    a, b = np.array([0.4, 0.6]), np.array([0.7, 0.3])
    initial = 0.75 * np.outer(a, b)
    result = fit_weighted_baseline(
        "gw",
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        a,
        b,
        0.75,
        {"product": initial},
        CFG,
        ROOT,
    )
    for record in result["starts"]:
        if record["native_success"]:
            assert record["native_feasible"] and record["residual"] <= 1e-8
        else:
            assert result["status"] == "WARNING"
            assert result["chosen_incumbent_type"] == "initial"
            assert result["optimization_status"] == "initial_incumbents_only"
    assert abs(float(result["plan"].sum()) - 0.75) <= 1e-8


def test_tiny_negative_native_is_preserved_but_excluded_from_all_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    epsilon = 1e-14
    invalid = np.array([[0.375 + epsilon, -epsilon], [0.0, 0.375]])

    def native(*args: object, **kwargs: object) -> tuple[np.ndarray, dict[str, object]]:
        nonlocal calls
        calls += 1
        plan = invalid.copy() if calls == 1 else np.asarray(kwargs["G0"], dtype=float).copy()
        loss = 0.5 * 0.75 * float(plan.sum())
        return plan, {"partial_fgw_dist": loss, "loss": [loss]}

    original_clone = weighted._clone_function

    def clone(function: object, bindings: dict[str, object]) -> object:
        if getattr(function, "__name__", "") == "partial_fused_gromov_wasserstein":
            return native
        return original_clone(function, bindings)

    monkeypatch.setattr(weighted, "_clone_function", clone)
    a = np.array([0.5, 0.5])
    result = fit_weighted_baseline(
        "partial_fgw_050",
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        a,
        a,
        0.75,
        {"tiny_negative": 0.75 * np.outer(a, a), "valid": np.diag([0.375, 0.375])},
        CFG,
        ROOT,
    )
    assert calls == 2
    assert np.array_equal(result["native_plans"]["tiny_negative"], invalid)
    record = result["starts"][0]
    assert record["residual"] < CFG["feasibility_tolerance"]
    assert not record["native_feasible"] and not record["native_success"]
    assert "negative probability" in record["error"]
    assert result["native_success_count"] == 1
    assert result["failed_starts"] == ["tiny_negative"]
    assert not any(
        item["start"] == "tiny_negative" and item["kind"] == "native"
        for item in result["tied_incumbents"]
    )
    assert np.all(result["plan"] >= 0)


@pytest.mark.parametrize("tie_atol,chosen", [(1e-12, "first"), (0.0, "second")])
def test_incumbent_selection_uses_ordered_frozen_near_tie_policy(
    tie_atol: float, chosen: str
) -> None:
    # The first product is slightly worse than the second cross assignment.
    # Labels or reference errors never enter the deterministic tie policy.
    e = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-12]])
    a = np.array([0.5, 0.5])
    starts = {"first": np.outer(a, a), "second": np.array([[0.0, 0.5], [0.5, 0.0]])}
    result = fit_weighted_baseline(
        "expression_ot",
        e,
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        a,
        a,
        1.0,
        starts,
        {**CFG, "tie_atol": tie_atol},
        ROOT,
    )
    assert result["chosenstart"] == chosen
    assert result["chosen_incumbent_type"] == "initial"
    assert np.array_equal(result["plan"], starts[chosen])
    assert result["minimum_objective"] == pytest.approx(1.0, abs=1e-15)
    assert result["tied_incumbents"][0]["start"] == chosen
    assert result["tied_incumbents"][-1]["kind"] == "native"
    assert len(result["tied_incumbents"]) == (3 if tie_atol else 2)
