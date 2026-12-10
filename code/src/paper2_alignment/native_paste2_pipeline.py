"""Capture and fit the cached PASTE2 native count pipeline without source edits.

This is an existing-method baseline, not a new alignment mechanism. Native
Poisson GLM-PCA, spatial normalization and raw partial-FGW objective are retained.
No file I/O or experiments are performed on import or by the preprocessing hook.
"""

from __future__ import annotations

import importlib
import inspect
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, isspmatrix_csr  # type: ignore[import-untyped]

from paper2_alignment.local_geometry_ot import Array, transport_residual
from paper2_alignment.p11_baselines import _clone_function, load_paste2
from paper2_alignment.weighted_baseline_transport import _capacities, _distances, partial_transport

_SEED = 1112302
_ALPHA = 0.1
_INWARD = 1e-12


class _NativeCallCaptured(Exception):
    """Exit the cloned top-level pipeline immediately before transport fitting."""


def _json_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in parameters.items():
        if isinstance(value, np.ndarray):
            result[name] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        elif isinstance(value, dict):
            result[name] = _json_parameters(value)
        elif value is None or isinstance(value, (str, bool, int)):
            result[name] = value
        elif isinstance(value, (float, np.floating)):
            scalar = float(value)
            if not np.isfinite(scalar):
                raise RuntimeError("A native parameter is nonfinite.")
            result[name] = scalar
        else:
            raise TypeError("Unsupported native metadata parameter: " + name)
    return result


def _defaults(function: Any) -> dict[str, Any]:
    return _json_parameters(
        {
            key: parameter.default
            for key, parameter in inspect.signature(function).parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }
    )


def _counts(
    values: csr_matrix, genes: tuple[str, ...], coordinates: Array
) -> tuple[csr_matrix, Array]:
    coords = np.asarray(coordinates, dtype=np.float64)
    if (
        not isspmatrix_csr(values)
        or values.ndim != 2
        or min(values.shape) == 0
        or values.shape[1] != len(genes)
        or coords.shape != (values.shape[0], 2)
        or not np.isfinite(coords).all()
        or not np.isfinite(values.data).all()
        or np.any(values.data < 0)
        or np.any(values.data != np.floor(values.data))
        or np.any(np.asarray(values.sum(axis=1)).ravel() <= 0)
    ):
        raise ValueError(
            "Require CSR nonnegative raw integer counts, positive libraries and xy coordinates."
        )
    return values.copy(), coords.copy()


def _prepare_native_representation(
    source_counts: csr_matrix,
    target_counts: csr_matrix,
    source_coordinates: Array,
    target_coordinates: Array,
    genes: tuple[str, ...],
    root: Path,
    cfg: dict[str, Any],
    *,
    a: Array,
    b: Array,
) -> dict[str, Any]:
    """Run native preprocessing once and intercept its first solver call.

    Counts have shapes (n,G)/(k,G); coordinates are (n,2)/(k,2) in their stored
    xy frames. The same unique ordered gene IDs describe both matrices. a/b
    are required normalized cluster-cell capacities, not count-derived weights.
    Only source/target raw counts and coordinates enter representation learning.
    Local function clones capture the GLM-PCA numerical return and terminate
    through a dedicated sentinel before any alignment, rather than returning a
    fabricated plan or objective. The caller reuses this one M/Dx/Dy for every
    budget and start. NumPy's process-local RNG state is restored on all exits.
    Raises ValueError for inputs and RuntimeError for native invalid outputs.
    """
    if (
        not genes
        or len(set(genes)) != len(genes)
        or any(not isinstance(g, str) or not g for g in genes)
    ):
        raise ValueError("Require nonempty unique shared gene identifiers in exact column order.")
    seed = cfg.get("glmpca_seed", _SEED)
    if type(seed) is not int or seed != _SEED:
        raise ValueError("The frozen native GLM-PCA seed is 1112302.")
    x, coordinates_x = _counts(source_counts, genes, source_coordinates)
    y, coordinates_y = _counts(target_counts, genes, target_coordinates)
    _, a, b, mass = _capacities(np.zeros((x.shape[0], y.shape[0])), a, b, 1.0)
    official, provenance = load_paste2(root)
    anndata = importlib.import_module("anndata")
    slice_x, slice_y = anndata.AnnData(X=x), anndata.AnnData(X=y)
    slice_x.var_names, slice_y.var_names = list(genes), list(genes)
    slice_x.obsm["spatial"], slice_y.obsm["spatial"] = coordinates_x, coordinates_y
    original_helper = official.glmpca_distance
    original_glmpca = original_helper.__globals__["glmpca"]
    original_solver = official.partial_fused_gromov_wasserstein
    original_extract = official.partial_pairwise_align.__globals__["extract_data_matrix"]
    captured: dict[str, Any] = {}
    gene_orders: list[tuple[str, ...]] = []

    def extract_checked(adata: Any, rep: Any) -> Any:
        order = tuple(adata.var.index.tolist())
        if order != genes:
            raise RuntimeError(
                "Native shared-gene intersection dropped or reordered an input gene."
            )
        gene_orders.append(order)
        return original_extract(adata, rep)

    def glmpca_recording(*args: Any, **kwargs: Any) -> Any:
        bound = inspect.signature(original_glmpca).bind(*args, **kwargs)
        bound.apply_defaults()
        captured["glmpca_call"] = _json_parameters(dict(bound.arguments))
        result = original_glmpca(*args, **kwargs)
        captured["glmpca_result"] = result
        return result

    def intercept(*args: Any, **kwargs: Any) -> Any:
        bound = inspect.signature(original_solver).bind(*args, **kwargs)
        bound.apply_defaults()
        captured["solver_call"] = dict(bound.arguments)
        raise _NativeCallCaptured()

    helper = _clone_function(original_helper, {"glmpca": glmpca_recording})
    pipeline = _clone_function(
        official.partial_pairwise_align,
        {
            "glmpca_distance": helper,
            "partial_fused_gromov_wasserstein": intercept,
            "extract_data_matrix": extract_checked,
        },
    )
    initial = mass * np.outer(a, b)
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        try:
            pipeline(slice_x, slice_y, s=mass, G_init=initial, a_distribution=a, b_distribution=b)
        except _NativeCallCaptured:
            pass
        else:
            raise RuntimeError("Native pipeline did not reach the sentinel solver hook.")
    finally:
        np.random.set_state(state)
    if len(gene_orders) != 2 or "glmpca_result" not in captured or "solver_call" not in captured:
        raise RuntimeError("Native preprocessing capture was incomplete.")
    call, glm = captured["solver_call"], captured["glmpca_result"]
    matrix = np.asarray(call["M"], dtype=np.float64)
    if (
        matrix.shape != (x.shape[0], y.shape[0])
        or not np.isfinite(matrix).all()
        or np.any(matrix < 0)
        or matrix.max() <= 0
    ):
        raise RuntimeError("Native expression cost has an invalid shape, sign or scale.")
    dx, dy = _distances(call["C1"], call["C2"], matrix.shape)
    if min(float(dx.max()), float(dy.max())) <= 0:
        raise RuntimeError("Native normalized spatial distances have zero scale.")
    arrays: dict[str, Array | None] = {}
    expected = {
        "factors": (x.shape[0] + y.shape[0], 50),
        "loadings": (len(genes), 50),
        "coefX": (len(genes), 1),
    }
    for key in ("factors", "loadings", "coefX", "coefZ", "dev"):
        value = glm[key]
        array = None if value is None else np.asarray(value, dtype=np.float64).copy()
        if key != "coefZ" and array is None:
            raise RuntimeError("Missing native GLM-PCA numerical result: " + key)
        if array is not None and (
            not np.isfinite(array).all() or (key in expected and array.shape != expected[key])
        ):
            raise RuntimeError("Invalid native GLM-PCA result dimension or finiteness: " + key)
        arrays[key] = array
    dev = arrays["dev"]
    assert dev is not None
    controls = captured["glmpca_call"]["ctl"]
    if dev.ndim != 1 or not 1 <= len(dev) <= controls["maxIter"]:
        raise RuntimeError("Invalid native deviance trace length.")
    relative = None if len(dev) < 2 else float(abs(dev[-1] - dev[-2]) / (0.1 + abs(dev[-2])))
    criterion = len(dev) > 5 and relative is not None and relative < controls["eps"]
    return {
        "M": matrix.copy(),
        "Dx": dx.copy(),
        "Dy": dy.copy(),
        "a": a.copy(),
        "b": b.copy(),
        "captured_initial_plan": np.asarray(call["G0"], dtype=float).copy(),
        "genes": genes,
        "factors": arrays["factors"],
        "loadings": arrays["loadings"],
        "coef_x": arrays["coefX"],
        "coef_z": arrays["coefZ"],
        "deviance_trace": dev,
        "metadata": {
            "capture_only": True,
            "solver_executed": False,
            "seed": seed,
            "rng_state_restored": True,
            "native_top_defaults": _defaults(official.partial_pairwise_align),
            "native_solver_signature_defaults": _defaults(original_solver),
            "native_solver_call": _json_parameters(call),
            "glmpca_call": captured["glmpca_call"],
            "gene_ids": list(genes),
            "shared_gene_order_verified": True,
            "native_gene_filter": "top2000 total UMI; all supplied genes must be retained",
            "deviance_evaluations": len(dev),
            "native_last_relative_deviance_change": relative,
            "native_deviance_stopping_criterion_met": criterion,
            "native_maximum_deviance_evaluations_reached": len(dev) >= controls["maxIter"],
            "native_budget_exhausted_without_stopping_criterion": len(dev) >= controls["maxIter"]
            and not criterion,
            "returned_state_deviance_evaluated": criterion,
            "returned_state_deviance_scope": (
                "At budget exhaustion the final update follows dev[-1]; "
                "its deviance is not in the trace."
            ),
            "criterion_scope": (
                "Native pre-update deviance criterion only; no global-optimum claim."
            ),
        },
        "provenance": provenance,
    }


def prepare_native_representation(
    source_counts: csr_matrix,
    target_counts: csr_matrix,
    source_coordinates: Array,
    target_coordinates: Array,
    genes: tuple[str, ...],
    root: Path,
    cfg: dict[str, Any],
    *,
    a: Array,
    b: Array,
) -> dict[str, Any]:
    """Capture native preprocessing once, restoring NumPy RNG even on failure.

    Raw CSR counts are (n,G)/(k,G), finite xy coordinates (n,2)/(k,2), and
    ordered genes are shared exactly. Positive normalized a/b are the external
    cluster-cell measures. Returns native M/Dx/Dy, numerical GLM-PCA arrays,
    JSON-safe capture/stopping metadata and cached-source provenance; it runs
    no alignment and writes no files. Invalid inputs or native outputs raise.
    """
    state = np.random.get_state()
    try:
        return _prepare_native_representation(
            source_counts,
            target_counts,
            source_coordinates,
            target_coordinates,
            genes,
            root,
            cfg,
            a=a,
            b=b,
        )
    finally:
        np.random.set_state(state)


def _objective(matrix: Array, dx: Array, dy: Array, plan: Array) -> tuple[dict[str, float], Array]:
    contraction = (
        (dx**2 @ plan.sum(1))[:, None] + (dy**2 @ plan.sum(0))[None, :] - 2 * dx @ plan @ dy.T
    )
    linear, geometry = float(np.sum(matrix * plan)), float(np.sum(contraction * plan))
    components = {
        "expression_component": linear,
        "geometry_component": geometry,
        "weighted_expression_component": (1 - _ALPHA) * linear,
        "weighted_geometry_component": _ALPHA * geometry,
        "objective": (1 - _ALPHA) * linear + _ALPHA * geometry,
    }
    gradient = (1 - _ALPHA) * matrix + 2 * _ALPHA * contraction
    if not all(np.isfinite(v) for v in components.values()) or not np.isfinite(gradient).all():
        raise RuntimeError("Nonfinite independently computed native objective or gradient.")
    return components, gradient


def fit_native_paste2(
    M: Array,
    Dx: Array,
    Dy: Array,
    a: Array,
    b: Array,
    m: float,
    starts: dict[str, Array],
    root: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit the unmodified cached solver with raw native .9<M,P>+.1Q(P).

    M is (n,k), Dx/Dy are native-normalized (n,n)/(k,k), a/b are positive
    normalized capacities, and m is an externally supplied budget. Every start
    is strictly nonnegative and numerically feasible. Native defaults remain
    numItermax1000/tol1e-7/stopThr1e-9/stopThr2=1e-9/armijoFalse; all starts are
    explicit and inward-scaled by 1-1e-12. Original incumbents precede valid
    native outputs in fixed-order tie selection. Failed raw arrays are retained,
    never clipped. Returned FW gap uses a separate certified linear oracle and
    does not prove global optimality. No common-mass normalization is applied.
    """
    matrix, a, b, mass = _capacities(M, a, b, m)
    dx, dy = _distances(Dx, Dy, matrix.shape)
    if np.any(matrix < 0) or not starts:
        raise ValueError("Require nonnegative native expression costs and explicit starts.")
    feasible, dual = float(cfg.get("feasibility_tolerance", 1e-8)), float(
        cfg.get("lp_duality_gap_tolerance", 1e-8)
    )
    tie_atol = float(cfg.get("tie_atol", 1e-12))
    if (
        not all(np.isfinite(v) and v > 0 for v in (feasible, dual))
        or not np.isfinite(tie_atol)
        or tie_atol < 0
    ):
        raise ValueError("Invalid frozen numerical or tie tolerance.")
    initials = {key: np.asarray(value, dtype=float).copy() for key, value in starts.items()}
    incumbents: list[tuple[str, str, Array, dict[str, float]]] = []
    for name, initial in initials.items():
        if (
            initial.shape != matrix.shape
            or not np.isfinite(initial).all()
            or np.any(initial < 0)
            or transport_residual(initial, a, b, mass) > feasible
        ):
            raise ValueError("Invalid shared native start: " + name)
        incumbents.append((name, "initial", initial, _objective(matrix, dx, dy, initial)[0]))
    official, provenance = load_paste2(root)
    solver = official.partial_fused_gromov_wasserstein
    defaults = _defaults(solver)
    required = {"numItermax": 1000, "tol": 1e-7, "stopThr": 1e-9, "stopThr2": 1e-9, "armijo": False}
    if any(defaults.get(key) != value for key, value in required.items()):
        raise RuntimeError(
            "Frozen native PASTE2 solver defaults differ from the admitted contract."
        )
    records: list[dict[str, Any]] = []
    native_plans: dict[str, Array] = {}
    for name, initial in initials.items():
        native_initial = initial * (1 - _INWARD)
        record: dict[str, Any] = {
            "start": name,
            "initial_components": _objective(matrix, dx, dy, initial)[0],
            "initial_residual": transport_residual(initial, a, b, mass),
            "native_start_residual": transport_residual(native_initial, a, b, mass),
            "native_start_mass": float(native_initial.sum()),
            "native_start_inward_fraction": _INWARD,
            "native_success": False,
            "native_feasible": False,
            "inner_lp_certificates_available": False,
            "inner_emd_iteration_limit": 1_000_000,
            "outer_iteration_limit": 1000,
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                returned, log = solver(
                    matrix, dx, dy, a, b, alpha=_ALPHA, m=mass, G0=native_initial, log=True
                )
                plan = np.asarray(returned, dtype=np.float64)
                native_plans[name] = plan.copy()
                actual_mass = float(plan.sum())
                record.update(
                    native_shape=list(plan.shape),
                    native_actual_mass=actual_mass if np.isfinite(actual_mass) else None,
                )
                if plan.shape != matrix.shape or not np.isfinite(plan).all():
                    raise RuntimeError("Native PASTE2 returned an invalid shape or nonfinite plan.")
                residual = transport_residual(plan, a, b, mass)
                record.update(
                    residual=residual, native_feasible=residual <= feasible and not np.any(plan < 0)
                )
                if np.any(plan < 0) or residual > feasible:
                    raise RuntimeError("Native PASTE2 returned an infeasible probability plan.")
                components, _ = _objective(matrix, dx, dy, plan)
                logged = float(log["partial_fgw_cost"])
                trace = [float(v) for v in log["loss"]]
                if not np.isfinite(logged) or not all(np.isfinite(v) for v in trace):
                    raise RuntimeError("Native PASTE2 objective or trace is nonfinite.")
                difference = abs(logged - components["objective"])
                if difference > dual * max(1.0, abs(logged), abs(components["objective"])):
                    raise RuntimeError("Independent raw objective differs from the native log.")
                incumbents.append((name, "native", plan.copy(), components))
                record.update(components)
                record.update(
                    native_success=True,
                    logged_objective_native=logged,
                    objective_difference=difference,
                    objective_trace_native_units=trace,
                    iterations=len(trace),
                    hit_iteration_cap=len(trace) >= 1000,
                    native_stop="objective_change_or_zero_step_or_budget",
                )
            except (
                AssertionError,
                ValueError,
                RuntimeError,
                FloatingPointError,
                ZeroDivisionError,
            ) as error:
                record.update(error_type=type(error).__name__, error=str(error))
        record["warnings"] = [str(item.message) for item in caught]
        records.append(record)
    minimum = min(item[3]["objective"] for item in incumbents)
    tied = [item for item in incumbents if item[3]["objective"] <= minimum + tie_atol]
    name, kind, plan, components = tied[0]
    _, gradient = _objective(matrix, dx, dy, plan)
    oracle_cfg = {
        **cfg,
        "baseline_iteration_limit": 1000,
        "inner_emd_iteration_limit": 1_000_000,
        "baseline_tolerance": 1e-7,
    }
    oracle = partial_transport(gradient, a, b, mass, root, oracle_cfg)
    tangent = float(np.sum(gradient * plan))
    gap = tangent - float(oracle["certificate"]["dual_bound"])
    if gap < -dual * max(1.0, abs(tangent)):
        raise RuntimeError("Native selected-plan FW gap is significantly negative.")
    successes = sum(bool(item["native_success"]) for item in records)
    failed = [item["start"] for item in records if not item["native_success"]]
    return {
        "plan": plan.copy(),
        **components,
        "residual": transport_residual(plan, a, b, mass),
        "fw_gap": max(0.0, gap),
        "fw_gap_lower": tangent - float(oracle["objective"]),
        "fw_oracle_certificate": oracle["certificate"],
        "stationarity_pass": max(0.0, gap) <= float(cfg.get("stationarity_tolerance", 1e-8)),
        "chosenstart": name,
        "chosen_incumbent_type": kind,
        "minimum_objective": minimum,
        "tied_incumbents": [
            {"start": n, "kind": k, "objective": c["objective"]} for n, k, _, c in tied
        ],
        "tie_atol": tie_atol,
        "starts": records,
        "native_plans": native_plans,
        "native_success_count": successes,
        "failed_starts": failed,
        "status": "WARNING" if failed else "PASS",
        "optimization_status": (
            "native_return_available" if successes else "initial_incumbents_only"
        ),
        "effective_mass": mass,
        "nominal_mass": float(m),
        "mass_roundoff_difference": float(m) - mass,
        "alpha": _ALPHA,
        "solver_called": True,
        "provenance": provenance,
        "native_solver_signature_defaults": defaults,
        "objective_definition": (
            ".9*<native_M,P>+.1*Q(P); raw native objective, no mass normalization"
        ),
    }
