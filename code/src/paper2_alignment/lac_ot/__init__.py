"""Single LAC-OT prototype with observation-only local metric gating."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paper2_alignment.local_geometry_ot import (
    Array,
    IndexArray,
    LinearPlan,
    Neighborhoods,
    bounded_cost,
    expression_discrepancy,
    geometry_costs,
    solve,
)


@dataclass(frozen=True)
class AdaptivePatches:
    """Normalized root neighborhoods with raw spectral checks and ridge bounds."""

    members: IndexArray
    distances: Array
    eigen_ratio: Array
    eta: Array

    @property
    def valid(self) -> np.ndarray:
        """Return the observed roots for which the original covariance passed the gate."""
        return np.isfinite(self.eta)


@dataclass(frozen=True)
class AdaptiveCost:
    """Full candidate matrix, geometry diagnostics and observed root memberships."""

    cost: Array
    geometry: Array
    eligibility: np.ndarray
    source: AdaptivePatches
    target: AdaptivePatches


def covariance_patches(
    points: Array, neighbors: int, ridge: float, min_ratio: float
) -> AdaptivePatches:
    """Construct normalized rooted patches from finite rows (n, d), with K > d.

    Euclidean ties follow observation order. Ridge is relative to trace per dimension.
    Invalid roots retain their members, have zero-filled distances and infinite eta.
    """
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite coordinate rows with positive dimension.")
    n, d = x.shape
    if not d < neighbors < n or not np.isfinite(ridge) or ridge < 0 or not 0 < min_ratio <= 1:
        raise ValueError("Require d < K < n, nonnegative ridge and a positive spectral threshold.")
    pair_distances = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    np.fill_diagonal(pair_distances, np.inf)
    chosen = np.argsort(pair_distances, axis=1, kind="stable")[:, :neighbors]
    members = np.column_stack((np.arange(n), chosen)).astype(np.int64)
    rooted = x[members] - x[:, None]
    covariance = np.swapaxes(rooted, 1, 2) @ rooted / neighbors
    spectrum, axes = np.linalg.eigh(covariance)
    largest, smallest = spectrum[:, -1], spectrum[:, 0]
    ratio = np.divide(smallest, largest, out=np.zeros(n), where=largest > 0)
    valid = (largest > 0) & (ratio >= min_ratio)
    regularizer = ridge * np.mean(spectrum, axis=1)
    normalized = np.zeros_like(rooted)
    normalized[valid] = (rooted[valid] @ axes[valid]) / np.sqrt(
        d * (spectrum[valid] + regularizer[valid, None])
    )[:, None, :]
    distances = np.linalg.norm(normalized[:, :, None] - normalized[:, None, :], axis=-1)
    eta = np.divide(regularizer, smallest, out=np.full(n, np.inf), where=valid)
    return AdaptivePatches(members, distances, ratio, eta)


def build_cost(
    source: Array,
    target: Array,
    expression: Array,
    *,
    neighbors: int,
    ridge: float,
    min_ratio: float,
    weight: float,
) -> AdaptiveCost:
    """Build a finite (n_source, n_target) LAC-OT cost with no edge removal.

    The expression matrix is already dimensionless and nonnegative. Geometry values
    are meaningful only where both roots pass the gate.
    """
    if not 0 <= weight <= 1:
        raise ValueError("Geometry weight must be in [0, 1].")
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("Coordinate dimension must agree across sections.")
    if (
        expression.shape != (len(source), len(target))
        or not np.isfinite(expression).all()
        or np.any(expression < 0)
    ):
        raise ValueError("Expression cost must have the full finite nonnegative edge domain.")
    x, y = (covariance_patches(p, neighbors, ridge, min_ratio) for p in (source, target))
    _, geometry = geometry_costs(
        Neighborhoods(x.members, x.distances), Neighborhoods(y.members, y.distances)
    )
    eligible = x.valid[:, None] & y.valid[None, :]
    combined = np.where(eligible, (1 - weight) * expression + weight * geometry, expression)
    return AdaptiveCost(combined, geometry, eligible, x, y)


def fit(
    source: Array,
    target: Array,
    source_expression: Array,
    target_expression: Array,
    source_mass: Array,
    target_mass: Array,
    mass: float,
    *,
    neighbors: int,
    ridge: float,
    min_ratio: float,
    weight: float,
) -> LinearPlan:
    """Solve the LAC-OT fixed-mass LP with a feasible-dual objective certificate."""
    expression = bounded_cost(expression_discrepancy(source_expression, target_expression))
    design = build_cost(
        source,
        target,
        expression,
        neighbors=neighbors,
        ridge=ridge,
        min_ratio=min_ratio,
        weight=weight,
    )
    return solve(design.cost, source_mass, target_mass, mass)
