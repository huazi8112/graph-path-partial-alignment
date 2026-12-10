"""Independent P10-0 local-geometry partial transport with a linear certificate."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from itertools import permutations
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]
IndexArray: TypeAlias = NDArray[np.int64]


@dataclass(frozen=True)
class Neighborhoods:
    """Rooted patches with normalized distances and their observation indices."""

    members: IndexArray
    distances: Array


@dataclass(frozen=True)
class LinearPlan:
    """Fixed-mass plan with objective, feasible-dual bound and primal residual."""

    plan: Array
    objective: float
    dual_bound: float
    residual: float


def _rows(values: Array) -> Array:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty finite matrix of row observations.")
    return matrix


def expression_discrepancy(source: Array, target: Array) -> Array:
    """Mean squared expression discrepancy (n_source, n_target), with shared feature order."""
    x, y = _rows(source), _rows(target)
    if x.shape[1] != y.shape[1]:
        raise ValueError("Expression feature dimensions differ.")
    return np.mean((x[:, None] - y[None, :]) ** 2, axis=2)


def bounded_cost(discrepancy: Array) -> Array:
    """Map nonnegative squared discrepancy to the dimensionless cost d/(1+d)."""
    return discrepancy / (1 + discrepancy)


def neighborhoods(points: Array, k: int) -> Neighborhoods:
    """Directed k-nearest neighborhoods, centered on each observed coordinate row.

    The root is index zero in each patch. Coordinate units must agree within each
    slice. Distances are divided by the RMS of the k root-to-neighbor distances.
    Raises ValueError for invalid coordinates, k, or a zero-radius patch.
    """
    x = _rows(points)
    if not 2 <= k < len(x):
        raise ValueError("Require 2 <= k < the number of coordinates.")
    distances = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    ranked = distances.copy()
    np.fill_diagonal(ranked, np.inf)
    indices = np.argsort(ranked, axis=1, kind="stable")[:, :k]
    members = np.column_stack((np.arange(len(x)), indices)).astype(np.int64)
    patch = distances[members[:, :, None], members[:, None, :]]
    radii = np.sqrt(np.mean(patch[:, 0, 1:] ** 2, axis=1))
    if np.any(radii == 0):
        raise ValueError("A rooted patch has zero RMS radius.")
    return Neighborhoods(members, patch / radii[:, None, None])


def geometry_costs(source: Neighborhoods, target: Neighborhoods) -> tuple[Array, Array]:
    """Return radial and full rooted-patch costs of shape (n_source, n_target).

    The radial arm compares sorted normalized root radii. The full arm minimizes
    mean squared edge discrepancy over all permutations of the nonroot vertices.
    """
    x, y = source.distances, target.distances
    if x.shape[1:] != y.shape[1:]:
        raise ValueError("Rooted patches must have the same order.")
    n = x.shape[1]
    xr, yr = np.sort(x[:, 0, 1:], axis=1), np.sort(y[:, 0, 1:], axis=1)
    radial = np.mean((xr[:, None] - yr[None, :]) ** 2, axis=2)
    i, j = np.triu_indices(n, 1)
    flat_x = x[:, i, j]
    patch = np.full((len(x), len(y)), np.inf)
    for order in permutations(range(1, n)):
        perm = np.asarray((0,) + order)
        flat_y = y[:, perm[i], perm[j]]
        value = np.mean((flat_x[:, None] - flat_y[None, :]) ** 2, axis=2)
        np.minimum(patch, value, out=patch)
    return bounded_cost(radial), bounded_cost(patch)


def estimate_cardinality(discrepancy: Array, rms_cutoff: float) -> int:
    """Observed expression-only mass proxy via maximum cardinality of gated edges.

    The cutoff is in per-feature RMS expression units. Returns an integer count,
    which can be zero. The estimator assumes equal atom capacities in the pilot.
    """
    d = _rows(discrepancy)
    if not np.isfinite(rms_cutoff) or rms_cutoff < 0 or np.any(d < 0):
        raise ValueError("Require nonnegative discrepancy and a finite nonnegative cutoff.")
    sparse = importlib.import_module("scipy.sparse")
    graph = importlib.import_module("scipy.sparse.csgraph")
    edges = sparse.csr_matrix(d <= rms_cutoff**2)
    return int(np.count_nonzero(graph.maximum_bipartite_matching(edges, perm_type="column") >= 0))


def transport_residual(plan: Array, source: Array, target: Array, mass: float) -> float:
    """Return max nonnegativity, capacity and mass error for a finite coupling."""
    return float(
        max(
            0,
            -plan.min(),
            (plan.sum(axis=1) - source).max(),
            (plan.sum(axis=0) - target).max(),
            abs(plan.sum() - mass),
        )
    )


def solve(cost: Array, source: Array, target: Array, mass: float) -> LinearPlan:
    """Minimize <cost, plan> with nonnegative entries, capacity vectors and fixed mass.

    Costs may be negative. Capacities are in common mass units and need not sum to
    one. Uses a sparse LP with a numerically checked feasible dual lower bound.
    Raises ValueError for infeasible inputs and RuntimeError for solver failure.
    """
    c = _rows(cost)
    a, b = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    n, m = c.shape
    if (
        a.shape != (n,)
        or b.shape != (m,)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(a < 0)
        or np.any(b < 0)
        or not np.isfinite(mass)
        or not 0 <= mass <= min(a.sum(), b.sum()) + 1e-12
    ):
        raise ValueError("Mass or capacity vectors incompatible with the cost matrix.")
    if mass == 0:
        return LinearPlan(np.zeros_like(c), 0.0, 0.0, 0.0)
    sparse = importlib.import_module("scipy.sparse")
    optimizer = importlib.import_module("scipy.optimize")
    columns = np.arange(n * m)
    rows = np.concatenate((np.repeat(np.arange(n), m), n + np.tile(np.arange(m), n)))
    capacities = sparse.csr_matrix(
        (np.ones(2 * n * m), (rows, np.tile(columns, 2))), shape=(n + m, n * m)
    )
    total = sparse.csr_matrix(np.ones((1, n * m)))
    result = optimizer.linprog(
        c.ravel(), A_ub=capacities, b_ub=np.r_[a, b], A_eq=total, b_eq=[mass], method="highs"
    )
    if not result.success:
        raise RuntimeError(f"Fixed-mass LP failed: {result.message}")
    plan = np.asarray(result.x, dtype=np.float64).reshape(c.shape)
    u, v = np.split(np.minimum(result.ineqlin.marginals, 0), [n])
    eta = float(np.min(c - u[:, None] - v[None, :]))
    lower = float(np.dot(a, u) + np.dot(b, v) + mass * eta)
    value = float(np.sum(c * plan))
    residual = transport_residual(plan, a, b, mass)
    scale = max(1.0, abs(value))
    if residual > 1e-8 or abs(value - lower) > 1e-8 * scale:
        raise RuntimeError(f"LP certificate failed: feasibility {residual:g}, gap {value-lower:g}.")
    return LinearPlan(plan, value, lower, residual)
