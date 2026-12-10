"""Native-source hook and tiny solver checks; no admitted-data experiments."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

import paper2_alignment.native_paste2_pipeline as native
from paper2_alignment.p11_baselines import _clone_function, load_paste2

pytestmark = pytest.mark.paste2

ROOT = Path(__file__).resolve().parents[2]
CFG = {
    "glmpca_seed": 1112302,
    "tie_atol": 1e-12,
    "feasibility_tolerance": 1e-8,
    "lp_duality_gap_tolerance": 1e-8,
    "stationarity_tolerance": 1e-8,
}


def _fixture() -> tuple[Any, ...]:
    # Deliberately nonsorted names check that native intersect preserves order.
    genes = tuple(f"gene_{60 - i:03d}" for i in range(60))
    x = csr_matrix(np.arange(180).reshape(3, 60) % 7 + 1)
    y = csr_matrix(np.arange(240).reshape(4, 60) % 9 + 1)
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    yy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]])
    a, b = np.array([0.2, 0.3, 0.5]), np.array([0.1, 0.2, 0.3, 0.4])
    return x, y, xy, yy, genes, a, b


def _fake_representation(
    monkeypatch: pytest.MonkeyPatch,
    dev: np.ndarray | None = None,
) -> list[np.ndarray]:
    official, provenance = load_paste2(ROOT)
    inputs: list[np.ndarray] = []

    def glmpca(
        Y: np.ndarray,
        L: int,
        fam: str = "poi",
        ctl: dict[str, Any] = {"maxIter": 1000, "eps": 1e-4, "optimizeTheta": True},
        penalty: int = 1,
        verbose: bool = False,
        init: dict[str, Any] = {"factors": None, "loadings": None},
        nb_theta: int = 100,
        X: Any = None,
        Z: Any = None,
        sz: Any = None,
    ) -> dict[str, Any]:
        inputs.append(np.asarray(Y).copy())
        assert fam == "poi" and L == 50 and penalty == 1
        assert ctl == {"maxIter": 1000, "eps": 1e-4, "optimizeTheta": True}
        # Consume seeded global RNG deliberately; the wrapper must restore it.
        jitter = float(np.random.random()) * 1e-6
        factors = np.arange(Y.shape[1])[:, None] * np.linspace(0.1, 1.0, L)[None, :] + jitter
        return {
            "factors": factors,
            "loadings": np.ones((Y.shape[0], L)),
            "coefX": np.zeros((Y.shape[0], 1)),
            "coefZ": None,
            "dev": np.array([100.0, 90.0, 80.0, 70.0, 60.0, 59.999]) if dev is None else dev,
            "glmpca_family": object(),
        }

    helper = _clone_function(official.glmpca_distance, {"glmpca": glmpca})
    surrogate = SimpleNamespace(
        partial_pairwise_align=official.partial_pairwise_align,
        partial_fused_gromov_wasserstein=official.partial_fused_gromov_wasserstein,
        glmpca_distance=helper,
    )
    monkeypatch.setattr(native, "load_paste2", lambda root: (surrogate, provenance))
    return inputs


def test_native_hook_captures_defaults_all_genes_normalization_and_rng_without_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _fake_representation(monkeypatch)
    x, y, xy, yy, genes, a, b = _fixture()
    state: Any = np.random.get_state()
    result = native.prepare_native_representation(x, y, xy, yy, genes, ROOT, CFG, a=a, b=b)
    after: Any = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    assert len(seen) == 1
    assert np.array_equal(seen[0], np.vstack([x.toarray(), y.toarray()]).T)
    assert result["genes"] == genes and result["loadings"].shape == (60, 50)
    assert np.array_equal(result["a"], a) and np.array_equal(result["b"], b)
    assert np.array_equal(result["captured_initial_plan"], np.outer(a, b))
    factors = result["factors"]
    manual = np.sqrt(np.sum((factors[:3, None, :] - factors[None, 3:, :]) ** 2, axis=2))
    assert np.allclose(result["M"], manual, atol=1e-12, rtol=0)
    raw_dx = np.sqrt(np.sum((xy[:, None] - xy[None, :]) ** 2, axis=2))
    assert np.allclose(result["Dx"], raw_dx / raw_dx.max() * manual.max(), atol=1e-12, rtol=0)
    meta = result["metadata"]
    assert meta["capture_only"] and not meta["solver_executed"]
    assert meta["native_top_defaults"]["alpha"] == 0.1
    assert meta["native_top_defaults"]["dissimilarity"] == "glmpca"
    assert meta["native_solver_call"]["alpha"] == 0.1
    assert meta["native_solver_call"]["numItermax"] == 1000
    assert meta["glmpca_call"]["Y"]["shape"] == [60, 7]
    assert meta["native_deviance_stopping_criterion_met"]
    assert not meta["native_budget_exhausted_without_stopping_criterion"]
    json.dumps(meta, allow_nan=False)


@pytest.mark.parametrize("last_change,criterion", [(0.001, True), (1.0, False)])
def test_native_deviance_last_iteration_distinguishes_criterion_from_cap(
    monkeypatch: pytest.MonkeyPatch,
    last_change: float,
    criterion: bool,
) -> None:
    dev = np.full(1000, 100.0)
    dev[-1] -= last_change
    _fake_representation(monkeypatch, dev=dev)
    x, y, xy, yy, genes, a, b = _fixture()
    result = native.prepare_native_representation(x, y, xy, yy, genes, ROOT, CFG, a=a, b=b)
    meta = result["metadata"]
    assert meta["native_maximum_deviance_evaluations_reached"]
    assert meta["native_deviance_stopping_criterion_met"] is criterion
    assert meta["native_budget_exhausted_without_stopping_criterion"] is not criterion
    assert meta["returned_state_deviance_evaluated"] is criterion


def test_native_representation_invalid_inputs_do_not_trigger_rescue_or_change_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _fake_representation(monkeypatch)
    x, y, xy, yy, genes, a, b = _fixture()
    with pytest.raises(ValueError, match="seed"):
        native.prepare_native_representation(
            x, y, xy, yy, genes, ROOT, {**CFG, "glmpca_seed": 2}, a=a, b=b
        )
    with pytest.raises(ValueError, match="raw integer"):
        native.prepare_native_representation(
            x.astype(float) * 0.5, y, xy, yy, genes, ROOT, CFG, a=a, b=b
        )
    state: Any = np.random.get_state()
    # A malformed native result must fail without rank or normalization repair.
    _fake_representation(monkeypatch, dev=np.array([1.0, np.nan]))
    with pytest.raises(RuntimeError, match="finiteness"):
        native.prepare_native_representation(x, y, xy, yy, genes, ROOT, CFG, a=a, b=b)
    after: Any = np.random.get_state()
    assert np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    assert not seen


@pytest.mark.parametrize("mass", [0.75, 1.0])
def test_cached_native_solver_fractional_capacities_raw_objective_and_ties(mass: float) -> None:
    x = np.array([0.0, 1.0, 3.0])
    a = np.array([0.2, 0.3, 0.5])
    d = np.abs(x[:, None] - x[None, :])
    matrix = d**2 + 0.2
    initial = mass * np.diag(a)
    result = native.fit_native_paste2(
        matrix, d, d, a, a, mass, {"first": initial, "product": mass * np.outer(a, a)}, ROOT, CFG
    )
    assert result["native_success_count"] == 2
    assert result["objective"] == pytest.approx(0.9 * 0.2 * mass, abs=2e-12)
    assert result["residual"] <= 1e-8 and result["fw_gap"] <= 1e-8
    assert result["chosenstart"] == "first" and result["chosen_incumbent_type"] == "initial"
    assert result["tied_incumbents"][0]["kind"] == "initial"
    assert result["native_solver_signature_defaults"]["stopThr2"] == 1e-9
    assert result["native_solver_signature_defaults"]["numItermax"] == 1000
    for record in result["starts"]:
        assert record["objective_difference"] <= 1e-8
        assert record["native_start_mass"] == pytest.approx(mass * (1 - 1e-12))
    serialized = {
        key: value for key, value in result.items() if key not in ("plan", "native_plans")
    }
    json.dumps(serialized, allow_nan=False)


def test_one_representation_reused_and_tiny_negative_native_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official, provenance = load_paste2(ROOT)
    matrices: list[np.ndarray] = []

    def solver(
        M: np.ndarray,
        C1: np.ndarray,
        C2: np.ndarray,
        p: np.ndarray,
        q: np.ndarray,
        alpha: float,
        m: float | None = None,
        G0: np.ndarray | None = None,
        loss_fun: str = "square_loss",
        armijo: bool = False,
        log: bool = False,
        verbose: bool = False,
        numItermax: int = 1000,
        tol: float = 1e-7,
        stopThr: float = 1e-9,
        stopThr2: float = 1e-9,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        matrices.append(M.copy())
        assert G0 is not None and m is not None and alpha == 0.1
        plan = G0.copy()
        if len(matrices) == 1:
            plan = np.array([[m / 2 + 1e-14, -1e-14], [0.0, m / 2]])
        objective = 0.9 * float(np.sum(M * plan))
        return plan, {"partial_fgw_cost": objective, "loss": [objective]}

    surrogate = SimpleNamespace(partial_fused_gromov_wasserstein=solver)
    monkeypatch.setattr(native, "load_paste2", lambda root: (surrogate, provenance))
    a, matrix, d = np.array([0.5, 0.5]), np.full((2, 2), 0.2), np.zeros((2, 2))
    first = native.fit_native_paste2(
        matrix,
        d,
        d,
        a,
        a,
        0.75,
        {"bad": 0.75 * np.outer(a, a), "good": np.diag([0.375, 0.375])},
        ROOT,
        CFG,
    )
    second = native.fit_native_paste2(
        matrix, d, d, a, a, 1.0, {"product": np.outer(a, a)}, ROOT, CFG
    )
    assert all(np.array_equal(value, matrix) for value in matrices)
    assert first["native_plans"]["bad"][0, 1] == -1e-14
    assert first["failed_starts"] == ["bad"] and first["native_success_count"] == 1
    assert not any(
        item["start"] == "bad" and item["kind"] == "native" for item in first["tied_incumbents"]
    )
    assert first["objective"] == pytest.approx(0.9 * 0.2 * 0.75, abs=1e-12)
    assert second["objective"] == pytest.approx(0.9 * 0.2)
    assert np.all(first["plan"] >= 0)
    assert official.partial_fused_gromov_wasserstein is not solver
