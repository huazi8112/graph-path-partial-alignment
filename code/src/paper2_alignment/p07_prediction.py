"""Observable-only P07 geometry and mature OT adapters; no identity/evaluation imports."""

from __future__ import annotations

import importlib
import warnings
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components, dijkstra  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from .p07_contracts import FloatArray, PredictionPair, PredictionView, backend_mass

K_NEIGHBORS = 12
GW_ITERATIONS = 1000
GW_TOLERANCE = 1e-9


def capacity_check(a: FloatArray, b: FloatArray, mass: float) -> None:
    """Original (not independently normalized) capacities and fixed transported mass."""
    if (
        a.ndim != 1
        or b.ndim != 1
        or not len(a)
        or not len(b)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(a <= 0)
        or np.any(b <= 0)
        or not np.isfinite(mass)
        or mass <= 0
    ):
        raise ValueError("Invalid capacities or infeasible fixed mass.")
    backend_mass(a, b, mass)


def feasible_initial(a: FloatArray, b: FloatArray, mass: float) -> FloatArray:
    """Return m outer(a,b)/(sum(a)sum(b)), without oracle support or point labels."""
    capacity_check(a, b, mass)
    result = backend_mass(a, b, mass) * np.outer(a, b) / (a.sum() * b.sum())
    if np.any(result.sum(1) > a) or np.any(result.sum(0) > b):
        require_feasible(result, a, b, mass)
        scale = min(1.0, float(np.min(a / result.sum(1))), float(np.min(b / result.sum(0))))
        result *= np.nextafter(scale, 0.0)
    require_feasible(result, a, b, mass)
    return result


def plan_residuals(plan: FloatArray, a: FloatArray, b: FloatArray, mass: float) -> dict[str, float]:
    """Actual plan residuals, never a projected/repaired plan."""
    capacity_check(a, b, mass)
    if plan.shape != (len(a), len(b)) or not np.isfinite(plan).all():
        raise ValueError("Nonfinite plan or wrong dimensions.")
    return {
        "negative": float(max(0.0, -plan.min())),
        "mass_error": float(abs(plan.sum() - mass)),
        "row_excess": float(max(0.0, np.max(plan.sum(1) - a))),
        "column_excess": float(max(0.0, np.max(plan.sum(0) - b))),
    }


def require_feasible(plan: FloatArray, a: FloatArray, b: FloatArray, mass: float) -> None:
    """Frozen nonnegative/mass/per-capacity tolerances, generalized nodewise."""
    residuals = plan_residuals(plan, a, b, mass)
    if (
        residuals["negative"] > 1e-12
        or residuals["mass_error"] > 1e-8 * max(1.0, mass)
        or np.any(plan.sum(1) - a > 1e-8 * a + 1e-12)
        or np.any(plan.sum(0) - b > 1e-8 * b + 1e-12)
    ):
        raise ValueError("Plan violates frozen feasibility tolerances.")


def kl_expression(source: FloatArray, target: FloatArray) -> FloatArray:
    """Official-helper equivalent: normalize rows of (f+0.01), then directed KL."""
    if (
        source.ndim != 2
        or target.ndim != 2
        or source.shape[1] != target.shape[1]
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
        or np.any(source < 0)
        or np.any(target < 0)
    ):
        raise ValueError("Expected finite nonnegative features in the same gene order.")
    p, q = source + 0.01, target + 0.01
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    result = np.sum(p * np.log(p), axis=1)[:, None] - p @ np.log(q).T
    if result.min() < -1e-8 * max(1.0, float(np.max(np.abs(result)))):
        raise ValueError("KL cost has a material negative value.")
    return result  # Preserve tiny numerical negatives, as required by the protocol.


@dataclass(frozen=True)
class ObservedGraph:
    """Undirected edge list retaining explicit zero weights, anonymous row indices."""

    node_count: int
    first: np.ndarray
    second: np.ndarray
    weights: FloatArray


def build_graph(view: PredictionView, mode: str = "feature_spatial") -> ObservedGraph:
    """Frozen k=12 union graph including the full distance-tie shell.

    feature_spatial: pixel/common-spacing neighbors and expression-chord weights;
    ambient: same neighbors with spatial weights; feature_knn: expression neighbors.
    No shared mask, original identity, region center or graph-repair rule is accepted.
    """
    view.validate()
    n = len(view.node_index)
    if n <= K_NEIGHBORS or n > 4000 or mode not in {"feature_spatial", "ambient", "feature_knn"}:
        raise ValueError("Invalid frozen graph dimensions/mode.")
    values = view.features if mode == "feature_knn" else view.coordinates
    tree = cKDTree(values)
    distances, ids = tree.query(values, k=K_NEIGHBORS + 1, workers=1)
    pairs: set[tuple[int, int]] = set()
    for i in range(n):
        radius = float(distances[i][ids[i] != i][K_NEIGHBORS - 1])
        threshold = radius + 1e-12 * max(1.0, radius)
        neighbors = tree.query_ball_point(values[i], threshold)
        for j in neighbors:
            if j != i and np.linalg.norm(values[i] - values[j]) <= threshold:
                pairs.add((min(i, j), max(i, j)))
        if len(pairs) > 2000000:
            raise MemoryError("Graph edge resource cap exceeded; no automatic reduction.")
    edges = np.asarray(sorted(pairs), dtype=np.int64)
    weights_values = view.coordinates if mode == "ambient" else view.features
    weights = np.linalg.norm(weights_values[edges[:, 0]] - weights_values[edges[:, 1]], axis=1)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Graph edges must be finite and nonnegative.")
    return ObservedGraph(n, edges[:, 0], edges[:, 1], weights)


def graph_distances(graph: ObservedGraph) -> FloatArray:
    """Sparse graph paths; explicit zero edges stay stored, disconnections fail."""
    n, a, b, w = graph.node_count, graph.first, graph.second, graph.weights
    if (
        a.shape != b.shape
        or a.shape != w.shape
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(a < 0)
        or np.any(b >= n)
        or np.any(a >= b)
    ):
        raise ValueError("Invalid undirected edge list.")
    adjacency = csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    if connected_components(adjacency, directed=False)[0] != 1:
        raise ValueError("Disconnected graph: no fill edges or large-distance substitution.")
    distances = np.asarray(dijkstra(adjacency, directed=False), dtype=np.float64)
    validate_distances(distances)
    return distances


def validate_distances(values: FloatArray, *, squared: bool = False) -> None:
    """Nonnegative symmetric finite matrix with zero diagonal; no triangle claim for D^2."""
    if (
        values.dtype != np.float64
        or values.ndim != 2
        or values.shape[0] != values.shape[1]
        or not values.size
    ):
        raise ValueError("Distance/cost matrix must be square.")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite distances/costs.")
    tolerance = (1e-9 if squared else 1e-10) * max(1.0, float(np.max(np.abs(values))))
    if (
        values.min() < -tolerance
        or np.max(np.abs(values - values.T)) > tolerance
        or np.max(np.abs(np.diag(values))) > tolerance
    ):
        raise ValueError("Invalid symmetry, sign or diagonal.")


def gw_score(cx: FloatArray, cy: FloatArray, plan: FloatArray, mass: float) -> float:
    """Squared-cost difference /m^2 using actual marginals; no four-dimensional tensor."""
    validate_distances(cx, squared=True)
    validate_distances(cy, squared=True)
    if (
        plan.shape != (len(cx), len(cy))
        or not np.isfinite(plan).all()
        or not np.isfinite(mass)
        or mass <= 0
    ):
        raise ValueError("Score dimensions/mass invalid.")
    r, c = plan.sum(1), plan.sum(0)
    value = float(r @ (cx * cx) @ r + c @ (cy * cy) @ c - 2 * np.sum(plan * (cx @ plan @ cy.T)))
    return value / mass**2


def _solve_record(
    plan: Any,
    log: dict[str, Any],
    caught: list[Any],
    a: FloatArray,
    b: FloatArray,
    mass: float,
    started: float,
    *,
    linear: bool,
) -> dict[str, Any]:
    result = np.asarray(plan, dtype=np.float64)
    require_feasible(result, a, b, mass)
    status = "LP_RETURNED_NO_WARNING" if linear else "RETURNED_FEASIBLE_STOP_UNRESOLVED"
    loss = log.get("loss", [])
    if not linear and len(loss) - 1 >= GW_ITERATIONS:
        status = "ITERATION_LIMIT_OR_UNRESOLVED"
    if log.get("warning") is not None:
        status = "LP_WARNING"
    return {
        "plan": result,
        "native_log": log,
        "status": status,
        "warnings": [str(item.message) for item in caught],
        "seconds": perf_counter() - started,
        "residuals": plan_residuals(result, a, b, mass),
        "global_optimum_certified": False,
    }


def solve_expression(pair: PredictionPair) -> dict[str, Any]:
    """B0 partial LP, no G0 argument; library failures propagate without silent repair."""
    pair.validate()
    ot = importlib.import_module("ot")
    if ot.__version__ != "0.9.6.post1":
        raise RuntimeError("Frozen POT version required.")
    a, b, mass = pair.source.capacities, pair.target.capacities, pair.mass
    effective_mass = backend_mass(a, b, mass)
    cost = kl_expression(pair.source.features, pair.target.features)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan, log = ot.partial.partial_wasserstein(
            a, b, cost, m=effective_mass, nb_dummies=1, log=True, numItermax=100000
        )
    record = _solve_record(plan, log, caught, a, b, mass, start, linear=True)
    record["effective_parameters"] = {
        "m": effective_mass,
        "m_nominal": mass,
        "nb_dummies": 1,
        "numItermax": 100000,
        "G0_supplied": False,
    }
    return record


def solve_geometry(cx: FloatArray, cy: FloatArray, pair: PredictionPair) -> dict[str, Any]:
    """B3--B6 adapter, single feasible start and frozen POT budget/return semantics."""
    pair.validate()
    validate_distances(cx, squared=True)
    validate_distances(cy, squared=True)
    a, b, mass = pair.source.capacities, pair.target.capacities, pair.mass
    effective_mass = backend_mass(a, b, mass)
    if (len(cx), len(cy)) != (len(a), len(b)):
        raise ValueError("Costs differ from prediction rows.")
    ot = importlib.import_module("ot")
    if ot.__version__ != "0.9.6.post1":
        raise RuntimeError("Frozen POT version required.")
    initial = feasible_initial(a, b, mass)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan, log = ot.gromov.partial_gromov_wasserstein(
            cx,
            cy,
            p=a,
            q=b,
            m=effective_mass,
            G0=initial,
            loss_fun="square_loss",
            nb_dummies=1,
            numItermax=GW_ITERATIONS,
            tol=GW_TOLERANCE,
            symmetric=True,
            warn=True,
            log=True,
        )
    record = _solve_record(plan, log, caught, a, b, mass, start, linear=False)
    score = gw_score(cx, cy, record["plan"], mass)
    native = float(log["partial_gw_dist"]) / mass**2
    if abs(score - native) > 1e-8 * max(1.0, abs(score), abs(native)):
        raise ValueError("Independent matrix score disagrees with native objective.")
    record.update(
        initial=initial,
        objective=score,
        effective_parameters={
            "m": effective_mass,
            "m_nominal": mass,
            "numItermax": GW_ITERATIONS,
            "tol": GW_TOLERANCE,
            "nb_dummies": 1,
            "loss_fun": "square_loss",
            "symmetric": True,
        },
    )
    return record
