"""Budget forwarding/restoration tests with fake solvers; no biological inputs."""

from fractions import Fraction
from types import SimpleNamespace
from typing import Any, NoReturn

import numpy as np
import pytest

from paper2_alignment.p07_gw_budget import inner_emd_budget, recursive_stop_record, stable_gw_score


def test_stop_record_keeps_recursive_stagnation_distinct() -> None:
    record = recursive_stop_record([100.0, -1e-6, -1e-6], 1000, 1e-9)
    assert record["outer_updates"] == 2
    assert record["reason"] == "RELATIVE_RECURSIVE_LOSS_STAGNATION"
    assert record["early_recursive_stagnation"]
    assert not record["stationarity_certified"]


def test_stop_record_zero_loss_is_not_relative_convergence() -> None:
    record = recursive_stop_record([100.0, 0.0, 0.0], 2, 1e-9)
    assert record["reason"] == "ITERATION_LIMIT"
    assert record["relative_last_change"] is None


def test_stable_score_dense_partial_rational_reference() -> None:
    """Independent exact four-index sum checks dense unequal-size partial weights."""
    cx = np.array([[0, 4], [4, 0]], dtype=np.float64)
    cy = np.array([[0, 1, 9], [1, 0, 4], [9, 4, 0]], dtype=np.float64)
    plan = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.float64) / 8
    reference = (
        sum(
            (Fraction(float(cx[i, k])) - Fraction(float(cy[j, ell]))) ** 2
            * Fraction(float(plan[i, j]))
            * Fraction(float(plan[k, ell]))
            for i in range(2)
            for k in range(2)
            for j in range(3)
            for ell in range(3)
        )
        / Fraction(1, 2) ** 2
    )
    assert stable_gw_score(cx, cy, plan, 0.5) == float(reference)


def test_stable_score_small_residual_large_costs() -> None:
    """A representable cost difference survives without subtracting large squared sums."""
    cx = np.array([[0, 2**20], [2**20, 0]], dtype=np.float64)
    cy = cx.copy()
    cy[0, 1] += 2**-10
    cy[1, 0] += 2**-10
    assert stable_gw_score(cx, cy, np.eye(2) / 2, 1.0) == 2**-21


@pytest.mark.parametrize("positional", [True, False])
def test_only_budget_changes(positional: bool) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    returned = object()

    def fake(*args: Any, **kwargs: Any) -> object:
        calls.append((args, kwargs))
        return returned

    owner = SimpleNamespace(emd=fake)
    records: list[tuple[Any, ...]] = []
    with inner_emd_budget(owner, 100000, lambda *values: records.append(values)):
        actual = (
            owner.emd("a", "b", "cost", 1000, log=True)
            if positional
            else owner.emd("a", "b", "cost", numItermax=1000, log=True)
        )
        assert actual is returned
    assert owner.emd is fake
    args, kwargs = calls[0]
    assert args[:3] == ("a", "b", "cost") and kwargs["log"] is True
    assert (args[3] if positional else kwargs["numItermax"]) == 100000
    assert len(calls) == len(records) == 1


def test_restore_on_solver_exception() -> None:
    def fake(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError("original failure")

    owner = SimpleNamespace(emd=fake)
    with pytest.raises(RuntimeError, match="original failure"):
        with inner_emd_budget(owner, 100000, lambda *values: None):
            owner.emd(1, 2, 3, 1000)
    assert owner.emd is fake


def test_reject_unexpected_budget() -> None:
    def fake(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("Must not call solver")

    owner = SimpleNamespace(emd=fake)
    with pytest.raises(ValueError, match="Unexpected"):
        with inner_emd_budget(owner, 100000, lambda *values: None):
            owner.emd(1, 2, 3, 999)
    assert owner.emd is fake
