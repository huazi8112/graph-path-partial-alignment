"""Fixed-information PASTE2 and POT adapters for the P11 real-input comparison."""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path
from types import FunctionType
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

from paper2_alignment.local_geometry_ot import Array, transport_residual
from paper2_alignment.p07_inputs import file_hash
from paper2_alignment.runtime_dependencies import (
    PASTE2_COMMIT,
    PASTE2_SOURCE_URL,
    paste2_source_directory,
    paste2_source_identity,
    require_runtime,
)


def load_paste2(root: Path) -> tuple[Any, dict[str, Any]]:
    """Import fixed vendored PASTE2 using the explicitly selected interpreter.

    Every source and license file is hash-checked. Exact runtime versions are
    required; absent or mismatched dependencies fail without cached-environment
    fallback, installation, network requests or any sys.path changes.
    """
    hashes = paste2_source_identity(root)
    dependencies = require_runtime("paste2")
    official = importlib.import_module("third_party.paste2.PASTE2")
    expected = paste2_source_directory() / "PASTE2.py"
    if official.__file__ is None or Path(official.__file__).resolve() != expected.resolve():
        raise ValueError("Unexpected PASTE2 module origin.")
    return official, {
        "commit": PASTE2_COMMIT,
        "source_url": PASTE2_SOURCE_URL,
        "files": hashes,
        "dependencies": dependencies,
    }


def _contraction(x: Array, y: Array, plan: Array) -> Array:
    return (
        (x**2 @ plan.sum(axis=1))[:, None] + (y**2 @ plan.sum(axis=0))[None, :] - 2 * x @ plan @ y.T
    )


def _linear_minimum(gradient: Array, count: int) -> float:
    """Exact fixed-cardinality assignment oracle for equal atom capacities."""
    n = len(gradient)
    dummies = n - count
    costs = np.zeros((n + dummies, n + dummies))
    costs[:n, :n] = gradient
    costs[n:, n:] = np.inf
    rows, cols = linear_sum_assignment(costs)
    valid = (rows < n) & (cols < n)
    if int(valid.sum()) != count:
        raise RuntimeError("Gradient oracle returned an incorrect fixed cardinality.")
    return float(gradient[rows[valid], cols[valid]].sum() / n)


def fit_paste2(
    expression: Array,
    x: Array,
    y: Array,
    count: int,
    starts: dict[str, Array],
    cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Fit cached PASTE2 with common costs, equal atoms and fixed alpha 0.5.

    Inputs are finite square (n,n) expression costs and symmetric distances.
    Every supplied start is a feasible normalized-mass plan with total count/n.
    Pass atom-unit capacities of one, total count and M=count*expression to the
    official solver, then divide its plan by n. Its objective divided by count²
    equals 0.5*<expression,P>/mass + 0.5*Q(P)/mass². This is an explicitly adapted
    PASTE2 comparison, with no native feature estimation or cost normalization.
    Zero count returns the unique zero plan and undefined normalized objective.
    Raises ValueError for invalid inputs, RuntimeError for numerical failures.
    """
    expression, x, y = (np.asarray(a, dtype=np.float64) for a in (expression, x, y))
    n = len(expression)
    if (
        expression.shape != (n, n)
        or n == 0
        or x.shape != expression.shape
        or y.shape != expression.shape
        or type(count) is not int
        or not 0 <= count <= n
        or not all(np.isfinite(a).all() for a in (expression, x, y))
        or np.any(expression < 0)
        or not np.allclose(x, x.T, atol=1e-12, rtol=0)
        or not np.allclose(y, y.T, atol=1e-12, rtol=0)
    ):
        raise ValueError("Require equal-size finite costs, symmetric distances and integer count.")
    if count == 0:
        return {
            "plan": np.zeros_like(expression),
            "objective": None,
            "residual": 0.0,
            "fw_gap": None,
            "chosenstart": None,
            "start": None,
            "starts": [],
            "solver_called": False,
            "provenance": None,
        }
    if not starts:
        raise ValueError("Nonzero PASTE2 comparison requires explicit common starts.")
    iterations, tolerance = cfg["baseline_iteration_limit"], cfg["baseline_tolerance"]
    if (
        type(iterations) is not int
        or iterations <= 0
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Require a positive iteration limit and tolerance.")
    official, provenance = load_paste2(root)
    mass, capacity, units = count / n, np.full(n, 1 / n), np.ones(n)
    alpha = 0.5
    records: list[dict[str, Any]] = []
    best: dict[str, Any] = {}
    for name, initial in starts.items():
        initial = np.asarray(initial, dtype=float)
        if initial.shape != expression.shape or not np.isfinite(initial).all():
            raise ValueError("Invalid shared start: " + name)
        if transport_residual(initial, capacity, capacity, mass) > 1e-8:
            raise ValueError("Infeasible shared start: " + name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            returned, log = official.partial_fused_gromov_wasserstein(
                count * expression,
                x,
                y,
                units,
                units,
                alpha=alpha,
                m=count,
                G0=n * initial,
                loss_fun="square_loss",
                armijo=False,
                log=True,
                verbose=False,
                numItermax=iterations,
                tol=tolerance,
                stopThr=tolerance,
                stopThr2=tolerance * count**2,
            )
        plan = np.asarray(returned, dtype=np.float64) / n
        residual = transport_residual(plan, capacity, capacity, mass)
        if not np.isfinite(plan).all() or residual > 1e-8:
            raise RuntimeError("PASTE2 returned an infeasible plan.")
        contraction = _contraction(x, y, plan)
        value = float(
            (1 - alpha) * np.sum(expression * plan) / mass
            + alpha * np.sum(contraction * plan) / mass**2
        )
        logged = float(log["partial_fgw_cost"]) / count**2
        if abs(value - logged) > 1e-8 * max(1.0, abs(value), abs(logged)):
            raise RuntimeError("Independent PASTE2 objective differs from native log.")
        gradient = (1 - alpha) * expression / mass + 2 * alpha * contraction / mass**2
        gap = max(0.0, float(np.sum(gradient * plan)) - _linear_minimum(gradient, count))
        trace = list(map(float, log["loss"]))
        record = {
            "start": name,
            "objective": value,
            "logged_objective_normalized": logged,
            "logged_objective_native": float(log["partial_fgw_cost"]),
            "objective_difference": abs(value - logged),
            "residual": residual,
            "fw_gap": gap,
            "iterations": len(trace),
            "hit_iteration_cap": len(trace) >= iterations,
            "objective_trace_native_units": trace,
            "warnings": [str(w.message) for w in caught],
            "native_stop": "objective_change_or_zero_step_or_budget",
            "native_inner_emd_limit": 1_000_000,
            "native_stopThr": tolerance,
            "native_stopThr2": tolerance * count**2,
            "native_tol_used_for_stopping": False,
        }
        records.append(record)
        if not best or value < best["objective"]:
            best = {
                "plan": plan,
                "objective": value,
                "residual": residual,
                "fw_gap": gap,
                "chosenstart": name,
                "start": name,
            }
    return {**best, "starts": records, "solver_called": True, "provenance": provenance}


def _load_pot(root: Path) -> tuple[Any, Any, dict[str, Any]]:
    """Bind the exact local POT source whose nested iteration-budget defect was observed."""
    require_runtime("pot")
    pot = importlib.import_module("ot")
    optim = importlib.import_module("ot.optim")
    if pot.__version__ != "0.9.6.post1":
        raise ValueError("The repair applies only to frozen POT 0.9.6.post1.")
    expected = {
        "ot.optim": "5a20da1c0413b6711d3c2551816733ea5d81a0701bf0de97ee4569628672e27c",
        "ot.gromov._partial": "8b2c9cb77bc83d85b64e9ce370b69cc429fe5ecf85d96acfe15af88c6746d134",
        "ot.lp._network_simplex": (
            "c90e1724a0f3e1cdc782ad80132a278b08be21cd4fb4f7a0ba016b25c2dff14b"
        ),
    }
    sources = {}
    for name, digest in expected.items():
        module = importlib.import_module(name)
        if module.__file__ is None:
            raise RuntimeError("POT module has no source identity.")
        path = Path(module.__file__).resolve()
        if file_hash(path) != digest:
            raise ValueError("POT source differs from the diagnosed version: " + name)
        # Module names remain stable when the caller selects an external interpreter.
        sources[name] = digest
    return pot, optim, {"pot_version": pot.__version__, "source_sha256": sources}


def _clone_function(function: Any, bindings: dict[str, Any]) -> Any:
    """Copy function bytecode/defaults and replace named globals in the copy only."""
    copied = FunctionType(
        function.__code__,
        {**function.__globals__, **bindings},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    copied.__kwdefaults__ = function.__kwdefaults__
    return copied


def _emd_certificate(
    a: Array, b: Array, cost: Array, plan: Array, log: dict[str, Any]
) -> dict[str, Any]:
    primal = float(np.sum(cost * plan))
    dual = float(np.dot(a, log["u"]) + np.dot(b, log["v"]))
    dual_violation = float(
        max(0, np.max(np.asarray(log["u"])[:, None] + np.asarray(log["v"])[None, :] - cost))
    )
    # Subtracting the largest violation from every source potential makes the
    # dual feasible (up to floating arithmetic), even for an interrupted LP.
    dual_bound = dual - float(a.sum()) * dual_violation
    return {
        "warning": log["warning"],
        "result_code": int(log["result_code"]),
        "objective": primal,
        "raw_dual_value": dual,
        "dual_bound": dual_bound,
        "duality_gap": primal - dual_bound,
        "certificate_valid": log["warning"] is None,
        "residual": max(
            float(np.max(np.abs(plan.sum(1) - a))),
            float(np.max(np.abs(plan.sum(0) - b))),
            max(0.0, -float(np.min(plan))),
        ),
        "dual_feasibility_residual": dual_violation,
    }


def diagnose_pot_inner_budget(
    expression: Array,
    x: Array,
    y: Array,
    count: int,
    alpha: float,
    budgets: list[int],
    root: Path,
) -> dict[str, Any]:
    """Solve only the saved product start's first LP at explicitly given EMD budgets.

    Inputs use equal atom capacities, count units of transported mass, and the
    same normalized-distance matrices as P11. No FGW iteration is performed.
    This diagnostic reproduces POT's one-dummy LP and reports native warnings,
    feasibility, objective, and primal-dual residuals; it does not tune a model.
    """
    _, optim, provenance = _load_pot(root)
    n = len(expression)
    if not 0 < count <= n or not budgets or any(type(v) is not int or v <= 0 for v in budgets):
        raise ValueError("Require positive feasible count and positive integer EMD budgets.")
    initial = np.full((n, n), count / n**2)
    linear_cost = (1 - alpha) * count * expression
    gradient = linear_cost + 2 * alpha * _contraction(x, y, initial)
    extended = np.zeros((n + 1, n + 1))
    extended[:n, :n] = gradient
    extended[-1, -1] = np.max(linear_cost) * 1e2
    capacities = np.append(np.ones(n), n - count)
    records = []
    for budget in budgets:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plan, log = optim.emd(capacities, capacities, extended, budget, log=True)
        records.append(
            {
                "inner_emd_iteration_limit": budget,
                **_emd_certificate(capacities, capacities, extended, plan, log),
                "captured_warnings": [str(w.message) for w in caught],
                "real_mass": float(plan[:n, :n].sum()),
                "dummy_to_dummy_mass": float(plan[-1, -1]),
            }
        )
    return {"alpha": alpha, "count": count, "provenance": provenance, "records": records}


def fit_pot(
    alpha: float,
    expression: Array,
    x: Array,
    y: Array,
    count: int,
    starts: dict[str, Array],
    cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Run unchanged POT partial FGW with separate inner and outer iteration budgets.

    All costs are finite equal-size (n,n) arrays, distances are symmetric, and
    start plans have capacity 1/n and mass count/n. Non-product starts must be
    integral in atom units, exactly as in the frozen P10 comparison. Product
    initialization uses POT's native G0=None. The scalar objective is
    (1-alpha)*<expression,P>/mass + alpha*Q(P)/mass**2. No global module state is
    patched: two cloned functions bind a local EMD budget wrapper. The objective,
    dummy count, line search, stopping thresholds and all start rules are unchanged.
    cfg must explicitly specify inner_emd_iteration_limit. Returns a feasible
    plan, independently rescored objective/FW gap, native traces, LP certificates
    and source identity. A FW gap is a stationarity certificate, not a global
    optimality guarantee. Raises ValueError/RuntimeError on invalid/numerical inputs.
    """
    expression, x, y = (np.asarray(a, dtype=np.float64) for a in (expression, x, y))
    n = len(expression)
    if (
        n == 0
        or expression.shape != (n, n)
        or x.shape != expression.shape
        or y.shape != expression.shape
        or type(count) is not int
        or not 0 <= count <= n
        or not 0 <= alpha <= 1
        or not all(np.isfinite(a).all() for a in (expression, x, y))
        or np.any(expression < 0)
        or not np.allclose(x, x.T, atol=1e-12, rtol=0)
        or not np.allclose(y, y.T, atol=1e-12, rtol=0)
    ):
        raise ValueError("Require finite square costs, symmetric distances and feasible count.")
    if count == 0:
        return {
            "plan": np.zeros_like(expression),
            "objective": None,
            "residual": 0.0,
            "fw_gap": None,
            "chosenstart": None,
            "start": None,
            "starts": [],
            "solver_called": False,
            "provenance": None,
        }
    iterations = cfg["baseline_iteration_limit"]
    inner_iterations = cfg["inner_emd_iteration_limit"]
    tolerance = cfg["baseline_tolerance"]
    if (
        not starts
        or any(type(v) is not int or v <= 0 for v in (iterations, inner_iterations))
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Require starts, positive separate budgets and tolerance.")
    pot, optim, provenance = _load_pot(root)
    emd_original = optim.emd
    inner_records: list[dict[str, Any]] = []

    def emd_with_budget(
        a: Array, b: Array, cost: Array, inherited_budget: int, **kwargs: Any
    ) -> Any:
        if inherited_budget != iterations or kwargs.get("log") is not True:
            raise RuntimeError("POT inner call no longer matches the diagnosed source contract.")
        plan, log = emd_original(a, b, cost, inner_iterations, **kwargs)
        inner_records.append(_emd_certificate(a, b, cost, plan, log))
        return plan, log

    partial_cg = _clone_function(optim.partial_cg, {"emd": emd_with_budget})
    solver = _clone_function(
        pot.gromov.partial_fused_gromov_wasserstein, {"partial_cg": partial_cg}
    )
    mass, capacity, units = count / n, np.full(n, 1 / n), np.ones(n)
    best: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    for name, initial in starts.items():
        initial = np.asarray(initial, dtype=float)
        if initial.shape != expression.shape or not np.isfinite(initial).all():
            raise ValueError("Invalid shared start: " + name)
        if transport_residual(initial, capacity, capacity, mass) > 1e-8:
            raise ValueError("Infeasible shared start: " + name)
        warm = None if name == "product" else np.rint(initial * n)
        if warm is None:
            if not np.allclose(initial, np.full((n, n), mass / n**2), atol=1e-12, rtol=0):
                raise ValueError("Named product start differs from native product initialization.")
        elif (
            np.max(np.abs(warm - initial * n)) > 1e-8
            or transport_residual(warm, units, units, count) != 0
        ):
            raise ValueError("Invalid warm start in atom units: " + name)
        inner_records.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            returned, log = solver(
                count * expression,
                x,
                y,
                units,
                units,
                m=count,
                G0=warm,
                alpha=alpha,
                log=True,
                loss_fun="square_loss",
                symmetric=True,
                warn=True,
                nb_dummies=1,
                numItermax=iterations,
                tol=tolerance,
            )
        plan = np.asarray(returned, dtype=float) / n
        residual = transport_residual(plan, capacity, capacity, mass)
        if not np.isfinite(plan).all() or residual > cfg.get("feasibility_tolerance", 1e-8):
            raise RuntimeError("POT returned an infeasible plan.")
        contraction = _contraction(x, y, plan)
        value = float(
            (1 - alpha) * np.sum(expression * plan) / mass
            + alpha * np.sum(contraction * plan) / mass**2
        )
        logged = float(log["partial_fgw_dist"]) / count**2
        if abs(value - logged) > 1e-8:
            raise RuntimeError("Independent POT objective differs from native log.")
        gradient = (1 - alpha) * expression / mass + 2 * alpha * contraction / mass**2
        gap = max(0.0, float(np.sum(gradient * plan)) - _linear_minimum(gradient, count))
        trace = list(map(float, log["loss"]))
        records.append(
            {
                "start": name,
                "objective": value,
                "logged_objective_normalized": logged,
                "logged_objective_native": float(log["partial_fgw_dist"]),
                "objective_difference": abs(value - logged),
                "objective_trace_native_units": trace,
                "residual": residual,
                "fw_gap": gap,
                "iterations": len(trace) - 1,
                "hit_iteration_cap": len(trace) - 1 >= iterations,
                "warnings": [str(w.message) for w in caught],
                "inner_emd_iteration_limit": inner_iterations,
                "outer_iteration_limit": iterations,
                "inner_lp_certificates": list(inner_records),
                "native_stopThr": tolerance,
                "native_stopThr2": 0.0,
                "nb_dummies": 1,
            }
        )
        if not best or value < best["objective"]:
            best = {
                "plan": plan,
                "objective": value,
                "residual": residual,
                "fw_gap": gap,
                "chosenstart": name,
                "start": name,
            }
    if optim.emd is not emd_original:
        raise RuntimeError("Unexpected change of POT's module-level EMD function.")
    return {**best, "starts": records, "solver_called": True, "provenance": provenance}
