"""General-capacity common-cost baselines; no new alignment objective or solver.

The cached official PASTE2 and POT sources remain unchanged. Plans use source
rows, target columns, separately normalized observed cell masses, and a supplied
diagnostic transport budget. Nonlinear FW gaps certify stationarity only.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np

from paper2_alignment.local_geometry_ot import Array, transport_residual
from paper2_alignment.p11_baselines import _clone_function, _emd_certificate, _load_pot, load_paste2

_INWARD_FRACTION = 1e-12
_MASS_ROUNDOFF = 1e-12
_ALPHAS = {
    "expression_ot": 0.0,
    "gw": 1.0,
    "partial_fgw_025": 0.25,
    "partial_fgw_050": 0.5,
    "partial_fgw_075": 0.75,
    "paste2_common": 0.5,
}


def _capacities(cost: Array, a: Array, b: Array, mass: float) -> tuple[Array, Array, Array, float]:
    c = np.asarray(cost, dtype=np.float64)
    source, target = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (
        c.ndim != 2
        or min(c.shape, default=0) == 0
        or source.shape != (c.shape[0],)
        or target.shape != (c.shape[1],)
        or not all(np.isfinite(v).all() for v in (c, source, target))
        or np.any(source <= 0)
        or np.any(target <= 0)
        or not np.isfinite(mass)
        or mass <= 0
        or abs(float(source.sum()) - 1) > _MASS_ROUNDOFF
        or abs(float(target.sum()) - 1) > _MASS_ROUNDOFF
    ):
        raise ValueError(
            "Require finite costs, positive separately normalized capacities and mass."
        )
    effective = min(float(mass), float(source.sum()), float(target.sum()))
    if mass - effective > _MASS_ROUNDOFF:
        raise ValueError(
            "Supplied mass exceeds available capacity beyond frozen roundoff allowance."
        )
    return c, source, target, effective


def _settings(cfg: dict[str, Any]) -> tuple[int, int, float, float, float]:
    outer, inner = cfg["baseline_iteration_limit"], cfg["inner_emd_iteration_limit"]
    tol = float(cfg["baseline_tolerance"])
    feasible = float(cfg.get("feasibility_tolerance", 1e-8))
    dual = float(cfg.get("lp_duality_gap_tolerance", 1e-8))
    if (
        type(outer) is not int
        or type(inner) is not int
        or min(outer, inner) <= 0
        or not all(np.isfinite(v) and v > 0 for v in (tol, feasible, dual))
    ):
        raise ValueError("Require positive explicit iteration budgets and numerical tolerances.")
    return outer, inner, tol, feasible, dual


def _check_lp(record: dict[str, Any], feasible: float, dual: float) -> None:
    scale = max(1.0, abs(float(record["objective"])))
    if (
        not all(
            np.isfinite(record[key])
            for key in ("objective", "dual_bound", "duality_gap", "residual")
        )
        or record["warning"] is not None
        or record["residual"] > feasible
        or abs(record["duality_gap"]) > dual * scale
    ):
        raise RuntimeError("Cached EMD failed the frozen feasibility or primal-dual certificate.")


def partial_transport(
    cost: Array,
    a: Array,
    b: Array,
    m: float,
    root: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Solve a fixed-mass linear OT with fractional source/target capacities.

    Parameters
    ----------
    cost : float64 (n, k)
        Finite real costs, including negative gradient costs.
    a, b : float64 (n,), (k,)
        Positive separately normalized capacities in observed-cell mass units.
    m : float
        External positive budget. Only an excess <=1e-12 over floating capacity
        sums is replaced by their minimum; larger excess is rejected.

    Returns
    -------
    dict
        Plan, unnormalized linear objective, corrected feasible dual bound and
        augmented EMD certificate. Dummy-to-dummy flow must be <=1e-12. Raises
        ValueError on invalid inputs, RuntimeError on an uncertified solve.
    """
    c, source, target, mass = _capacities(cost, a, b, m)
    _, inner, _, feasible, dual = _settings(cfg)
    pot, _, provenance = _load_pot(root)
    minimum = float(c.min())
    shifted = c - minimum
    extended = np.zeros((len(source) + 1, len(target) + 1), dtype=np.float64)
    extended[:-1, :-1] = shifted
    extended[-1, -1] = float(shifted.max()) + 1.0
    source_ext = np.r_[source, max(0.0, float(target.sum()) - mass)]
    target_ext = np.r_[target, max(0.0, float(source.sum()) - mass)]
    plan_ext, log = pot.emd(source_ext, target_ext, extended, numItermax=inner, log=True)
    plan_ext = np.asarray(plan_ext, dtype=np.float64)
    certificate = _emd_certificate(source_ext, target_ext, extended, plan_ext, log)
    _check_lp(certificate, feasible, dual)
    if plan_ext[-1, -1] > _MASS_ROUNDOFF:
        raise RuntimeError("Augmented linear oracle transported positive dummy-to-dummy mass.")
    plan = plan_ext[:-1, :-1].copy()
    value = float(np.sum(c * plan))
    lower = float(certificate["dual_bound"]) + minimum * mass
    residual = transport_residual(plan, source, target, mass)
    if residual > feasible or abs(value - lower) > dual * max(1.0, abs(value)):
        raise RuntimeError("Partial OT failed its independently corrected dual certificate.")
    certificate.update(
        {
            "extended_objective": certificate["objective"],
            "extended_dual_bound": certificate["dual_bound"],
            "objective": value,
            "dual_bound": lower,
            "duality_gap": value - lower,
            "partial_residual": residual,
            "cost_shift": minimum,
            "dummy_to_dummy_mass": float(plan_ext[-1, -1]),
            "inner_emd_iteration_limit": inner,
        }
    )
    return {
        "plan": plan,
        "objective": value,
        "certificate": certificate,
        "effective_mass": mass,
        "nominal_mass": float(m),
        "mass_roundoff_difference": float(m) - mass,
        "provenance": provenance,
    }


def _components(
    expression: Array, dx: Array, dy: Array, plan: Array, mass: float, alpha: float
) -> tuple[dict[str, float], Array]:
    contraction = (
        (dx**2 @ plan.sum(1))[:, None] + (dy**2 @ plan.sum(0))[None, :] - 2 * dx @ plan @ dy.T
    )
    linear = float(np.sum(expression * plan)) / mass
    geometry = float(np.sum(contraction * plan)) / mass**2
    components = {
        "expression_component": linear,
        "geometry_component": geometry,
        "weighted_expression_component": (1 - alpha) * linear,
        "weighted_geometry_component": alpha * geometry,
        "objective": (1 - alpha) * linear + alpha * geometry,
    }
    gradient = (1 - alpha) * expression / mass + 2 * alpha * contraction / mass**2
    if (
        not all(np.isfinite(value) for value in components.values())
        or not np.isfinite(gradient).all()
    ):
        raise RuntimeError("Nonfinite independently computed baseline objective or gradient.")
    return components, gradient


def _distances(dx: Array, dy: Array, shape: tuple[int, int]) -> tuple[Array, Array]:
    distances = tuple(np.asarray(v, dtype=np.float64) for v in (dx, dy))
    if any(
        d.shape != (size, size)
        or not np.isfinite(d).all()
        or np.any(d < 0)
        or not np.allclose(d, d.T, rtol=0, atol=1e-12)
        or not np.allclose(np.diag(d), 0, rtol=0, atol=1e-12)
        for d, size in zip(distances, shape)
    ):
        raise ValueError(
            "Require finite nonnegative symmetric distance matrices with zero diagonal."
        )
    return distances[0], distances[1]


def fit_weighted_baseline(
    method: str,
    expression: Array,
    dx: Array,
    dy: Array,
    a: Array,
    b: Array,
    m: float,
    starts: dict[str, Array],
    cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Fit a common-cost baseline using supplied weighted-mass feasible starts.

    E has shape (n,k), Dx/Dy shapes (n,n)/(k,k), and a/b are normalized positive
    capacities. Methods are expression_ot, gw, partial_fgw_025/050/075 and
    paste2_common. The last and partial_fgw_050 have the same mathematical
    objective and different cached implementations, not distinct new methods.
    Ordered original initials precede valid native returns. The first plan
    within cfg.tie_atol of their strict minimum is selected, and all ties are
    recorded. Native starts are multiplied by the frozen 1-1e-12
    inward factor; no source, assertion or intended capacity is patched.
    Returns all native plans, per-start records and a conservative FW gap from
    an independent certified partial LP. No global nonlinear optimum is claimed.
    """
    if method not in _ALPHAS:
        raise ValueError("Unknown weighted common-cost baseline: " + method)
    e, source, target, mass = _capacities(expression, a, b, m)
    if np.any(e < 0):
        raise ValueError("Expression costs must be nonnegative.")
    dx, dy = _distances(dx, dy, e.shape)
    outer, inner, tolerance, feasible, dual = _settings(cfg)
    tie_atol = float(cfg.get("tie_atol", 1e-12))
    if not np.isfinite(tie_atol) or tie_atol < 0:
        raise ValueError("Require a finite nonnegative frozen objective tie tolerance.")
    alpha = _ALPHAS[method]
    if not starts:
        raise ValueError("Explicit common starts are required.")
    initials = {name: np.asarray(value, dtype=np.float64).copy() for name, value in starts.items()}
    for name, initial in initials.items():
        if (
            initial.shape != e.shape
            or not np.isfinite(initial).all()
            or np.any(initial < 0)
            or transport_residual(initial, source, target, mass) > feasible
        ):
            raise ValueError("Invalid shared start: " + name)
    records: list[dict[str, Any]] = []
    native_plans: dict[str, Array] = {}
    incumbents: list[tuple[str, str, Array, dict[str, float]]] = []

    def consider(plan: Array, name: str, kind: str) -> dict[str, float]:
        components, _ = _components(e, dx, dy, plan, mass, alpha)
        incumbents.append((name, kind, plan.copy(), components))
        return components

    for name, initial in initials.items():
        consider(initial, name, "initial")
    if method == "expression_ot":
        solved = partial_transport(e, source, target, mass, root, cfg)
        native_plans["global_lp"] = solved["plan"]
        components = consider(solved["plan"], "global_lp", "native")
        records.append(
            {
                "start": "global_lp",
                **components,
                "lp_certificate": solved["certificate"],
                "solver_called": True,
                "native_success": True,
                "native_feasible": True,
                "initial_incumbents": {
                    name: _components(e, dx, dy, initial, mass, alpha)[0]
                    for name, initial in initials.items()
                },
            }
        )
        provenance = solved["provenance"]
    else:
        pot, optim, provenance = _load_pot(root)
        original_emd = optim.emd
        inner_records: list[dict[str, Any]] = []

        def emd_with_budget(
            a_ext: Array, b_ext: Array, cost: Array, inherited_budget: int, **kwargs: Any
        ) -> Any:
            if inherited_budget != outer or kwargs.get("log") is not True:
                raise RuntimeError("Cached POT inner EMD source contract changed.")
            plan, log = original_emd(a_ext, b_ext, cost, inner, **kwargs)
            certificate = _emd_certificate(a_ext, b_ext, cost, plan, log)
            _check_lp(certificate, feasible, dual)
            inner_records.append(certificate)
            return plan, log

        cg = _clone_function(optim.partial_cg, {"emd": emd_with_budget})
        solver = _clone_function(pot.gromov.partial_fused_gromov_wasserstein, {"partial_cg": cg})
        if method == "paste2_common":
            official, provenance = load_paste2(root)
            solver = official.partial_fused_gromov_wasserstein
        for name, initial in initials.items():
            native_initial = initial * (1 - _INWARD_FRACTION)
            inner_records.clear()
            record: dict[str, Any] = {
                "start": name,
                "initial_components": _components(e, dx, dy, initial, mass, alpha)[0],
                "initial_residual": transport_residual(initial, source, target, mass),
                "native_start_residual": transport_residual(native_initial, source, target, mass),
                "native_start_mass": float(native_initial.sum()),
                "native_start_inward_fraction": _INWARD_FRACTION,
                "native_success": False,
                "native_feasible": False,
                "inner_lp_certificates_available": method != "paste2_common",
                "inner_emd_iteration_limit": inner if method != "paste2_common" else 1_000_000,
                "outer_iteration_limit": outer,
            }
            kwargs: dict[str, Any] = {
                "m": mass,
                "G0": native_initial,
                "alpha": alpha,
                "log": True,
                "loss_fun": "square_loss",
                "numItermax": outer,
                "tol": tolerance,
            }
            if method == "paste2_common":
                kwargs.update(
                    armijo=False, verbose=False, stopThr=tolerance, stopThr2=tolerance * mass**2
                )
            else:
                kwargs.update(symmetric=True, warn=True, nb_dummies=1)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    returned, log = solver(mass * e, dx, dy, source, target, **kwargs)
                    plan = np.asarray(returned, dtype=np.float64)
                    native_plans[name] = plan.copy()
                    record["native_shape"] = list(plan.shape)
                    actual_mass = float(plan.sum())
                    record["native_actual_mass"] = actual_mass if np.isfinite(actual_mass) else None
                    if plan.shape != e.shape or not np.isfinite(plan).all():
                        raise RuntimeError(
                            "Cached native plan has an invalid shape or nonfinite values."
                        )
                    residual = transport_residual(plan, source, target, mass)
                    record["residual"] = residual
                    record["native_feasible"] = residual <= feasible and not np.any(plan < 0)
                    if np.any(plan < 0):
                        raise RuntimeError("Cached native plan has negative probability entries.")
                    if not record["native_feasible"]:
                        raise RuntimeError("Cached nonlinear baseline returned an infeasible plan.")
                    components, _ = _components(e, dx, dy, plan, mass, alpha)
                    key = "partial_fgw_cost" if method == "paste2_common" else "partial_fgw_dist"
                    logged = float(log[key]) / mass**2
                    if not np.isfinite(logged):
                        raise RuntimeError("Cached native objective is nonfinite.")
                    difference = abs(components["objective"] - logged)
                    if difference > dual * max(1.0, abs(logged), abs(components["objective"])):
                        raise RuntimeError("Independent objective differs from the native log.")
                    trace = [float(value) for value in log["loss"]]
                    if not all(np.isfinite(value) for value in trace):
                        raise RuntimeError("Cached native objective trace is nonfinite.")
                    consider(plan, name, "native")
                    iterations = len(trace) - int(method != "paste2_common")
                    record.update(
                        {
                            **components,
                            "native_success": True,
                            "logged_objective_native": float(log[key]),
                            "logged_objective_normalized": logged,
                            "objective_difference": difference,
                            "objective_trace_native_units": trace,
                            "iterations": iterations,
                            "hit_iteration_cap": iterations >= outer,
                            "native_stop": "objective_change_or_zero_step_or_budget",
                        }
                    )
                except (AssertionError, ValueError, RuntimeError, FloatingPointError) as error:
                    record["error_type"] = type(error).__name__
                    record["error"] = str(error)
            record["warnings"] = [str(w.message) for w in caught]
            record["inner_lp_certificates"] = list(inner_records)
            records.append(record)
        if optim.emd is not original_emd:
            raise RuntimeError("Cached POT global EMD binding was unexpectedly modified.")
    minimum_objective = min(item[3]["objective"] for item in incumbents)
    tied = [item for item in incumbents if item[3]["objective"] <= minimum_objective + tie_atol]
    chosen_start, chosen_type, best_plan, best_components = tied[0]
    _, gradient = _components(e, dx, dy, best_plan, mass, alpha)
    oracle = partial_transport(gradient, source, target, mass, root, cfg)
    tangent = float(np.sum(gradient * best_plan))
    gap_upper = tangent - float(oracle["certificate"]["dual_bound"])
    gap_lower = tangent - float(oracle["objective"])
    if gap_upper < -dual * max(1.0, abs(tangent)):
        raise RuntimeError("Independent FW certificate has a significantly negative gap.")
    gap = max(0.0, gap_upper)
    successes = sum(bool(record["native_success"]) for record in records)
    failures = [record["start"] for record in records if not record["native_success"]]
    return {
        "plan": best_plan,
        **best_components,
        "residual": transport_residual(best_plan, source, target, mass),
        "fw_gap": gap,
        "fw_gap_lower": gap_lower,
        "fw_oracle_certificate": oracle["certificate"],
        "stationarity_pass": gap <= float(cfg.get("stationarity_tolerance", 1e-8)),
        "chosenstart": chosen_start,
        "chosen_incumbent_type": chosen_type,
        "minimum_objective": minimum_objective,
        "tie_atol": tie_atol,
        "tied_incumbents": [
            {"start": name, "kind": kind, "objective": components["objective"]}
            for name, kind, _, components in tied
        ],
        "starts": records,
        "native_plans": native_plans,
        "native_success_count": successes,
        "failed_starts": failures,
        "status": "WARNING" if failures else "PASS",
        "optimization_status": (
            "native_return_available" if successes else "initial_incumbents_only"
        ),
        "provenance": provenance,
        "effective_mass": mass,
        "nominal_mass": float(m),
        "mass_roundoff_difference": float(m) - mass,
        "alpha": alpha,
        "solver_called": True,
    }
