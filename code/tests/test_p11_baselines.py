"""Tiny analytic checks for the common-cost official PASTE2 adapter."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from paper2_alignment.p11_baselines import fit_paste2, fit_pot

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {"baseline_iteration_limit": 50, "baseline_tolerance": 1e-10}
POT_CONFIG = {**CONFIG, "inner_emd_iteration_limit": 1_000_000}


def test_zero_mass_has_no_normalized_objective() -> None:
    result = fit_paste2(np.ones((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), 0, {}, CONFIG, ROOT)
    assert result["objective"] is None and result["fw_gap"] is None
    assert not result["solver_called"]
    assert np.count_nonzero(result["plan"]) == 0


@pytest.mark.paste2
def test_exact_partial_diagonal_and_log_objective() -> None:
    distance = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]).astype(float)
    initial = np.diag([0.25, 0.25, 0.0, 0.0])
    result = fit_paste2(distance, distance, distance, 2, {"feasible": initial}, CONFIG, ROOT)
    assert result["objective"] == pytest.approx(0, abs=1e-12)
    assert result["fw_gap"] <= 1e-10
    assert np.trace(result["plan"]) == pytest.approx(0.5)
    assert result["residual"] <= 1e-10
    assert result["starts"][0]["objective_difference"] <= 1e-10


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75])
def test_separate_pot_budget_preserves_native_small_solution(alpha: float) -> None:
    ot = importlib.import_module("ot")
    original_emd = ot.optim.emd
    original_partial_cg = ot.optim.partial_cg
    distance = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]).astype(float)
    expression = distance + 0.25
    initial = np.diag([0.25, 0.25, 0.0, 0.0])
    native, native_log = ot.gromov.partial_fused_gromov_wasserstein(
        2 * expression,
        distance,
        distance,
        np.ones(4),
        np.ones(4),
        m=2,
        G0=initial * 4,
        alpha=alpha,
        log=True,
        loss_fun="square_loss",
        symmetric=True,
        warn=True,
        nb_dummies=1,
        numItermax=CONFIG["baseline_iteration_limit"],
        tol=CONFIG["baseline_tolerance"],
    )
    result = fit_pot(
        alpha, expression, distance, distance, 2, {"feasible": initial}, POT_CONFIG, ROOT
    )
    assert np.allclose(result["plan"], native / 4, rtol=0, atol=1e-12)
    assert result["objective"] == pytest.approx(float(native_log["partial_fgw_dist"]) / 4)
    assert result["objective"] == pytest.approx((1 - alpha) * 0.25)
    assert result["residual"] <= 1e-12
    assert result["fw_gap"] <= 1e-10
    assert ot.optim.emd is original_emd
    assert ot.optim.partial_cg is original_partial_cg
    for certificate in result["starts"][0]["inner_lp_certificates"]:
        assert certificate["warning"] is None
        assert certificate["residual"] <= 1e-12
        assert abs(certificate["duality_gap"]) <= 1e-10


def test_pot_zero_mass_and_explicit_inner_budget() -> None:
    zero = np.zeros((3, 3))
    result = fit_pot(0.5, zero, zero, zero, 0, {}, CONFIG, ROOT)
    assert result["objective"] is None and result["fw_gap"] is None
    assert not result["solver_called"]
    with pytest.raises(KeyError, match="inner_emd_iteration_limit"):
        fit_pot(0.5, zero, zero, zero, 1, {"product": np.full((3, 3), 1 / 27)}, CONFIG, ROOT)


@pytest.mark.paste2
def test_constant_expression_positive_objective_and_integer_units() -> None:
    # Every feasible plan has linear cost 2 and no geometric cost, hence J=1.
    expression = np.full((5, 5), 2.0)
    distance = np.zeros((5, 5))
    initial = np.full((5, 5), 3 / 125)
    result = fit_paste2(expression, distance, distance, 3, {"product": initial}, CONFIG, ROOT)
    assert result["objective"] == pytest.approx(1)
    assert result["starts"][0]["logged_objective_native"] == pytest.approx(9)
    assert result["starts"][0]["logged_objective_normalized"] == pytest.approx(1)
    assert result["plan"].sum() == pytest.approx(0.6)
    assert result["fw_gap"] <= 1e-10
