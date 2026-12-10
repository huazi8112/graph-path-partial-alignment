"""Bounds for the frozen rooted LAC distance objective on larger neighborhoods."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import permutations, product
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

_Float: TypeAlias = NDArray[np.float64]
_Index: TypeAlias = NDArray[np.int64]
_OPTIMIZE = importlib.import_module("scipy.optimize")
_DISTANCE = importlib.import_module("scipy.spatial.distance")
_SIGN_CHOICES = tuple(product((1, -1), repeat=2))


@lru_cache(maxsize=16)
def _edges(order: int) -> tuple[_Index, _Index]:
    left, right = np.triu_indices(order, 1)
    return left.astype(np.int64, copy=False), right.astype(np.int64, copy=False)


@dataclass(frozen=True)
class QueryPatch:
    """One patch with a virtual zero root and distances in frozen LAC units."""

    distances: _Float
    whitened: _Float
    valid: bool
    eigenvalue_ratio: float

    @cached_property
    def _sorted_edges(self) -> _Float:
        neighbors = len(self.whitened)
        left, right = _edges(neighbors + 1)
        edges = self.distances[left, right]
        return np.concatenate((np.sort(edges[:neighbors]), np.sort(edges[neighbors:])))

    @cached_property
    def _sorted_incident(self) -> _Float:
        nonroot = self.distances[1:, 1:]
        neighbors = len(nonroot)
        off_diagonal = ~np.eye(neighbors, dtype=np.bool_)
        return np.sort(nonroot[off_diagonal].reshape(neighbors, neighbors - 1), axis=1)


@dataclass(frozen=True)
class PatchBounds:
    """Bounds and optional exact bounded cost, or all None for an invalid pair."""

    grouped_lower: float | None
    row_lower: float | None
    row_upper: float | None
    coordinate_upper: float | None
    best_upper: float | None
    exact: float | None


def make_query_patch(offsets: _Float, ridge: float, min_ratio: float) -> QueryPatch:
    """Construct one patch from finite K-by-2 offsets to its virtual root, K > 2.

    The uncentered covariance about the root is X.T @ X / K. The frozen
    normalization divides principal-axis coordinates by
    sqrt(2 * (eigenvalue + ridge * mean_eigenvalue)). The raw smallest-to-largest
    eigenvalue ratio determines validity before ridge. Invalid patches retain
    the ratio and have zero-filled distances [K+1, K+1] and coordinates [K, 2].
    Raises ValueError for invalid input or nonfinite intermediate arithmetic.
    """
    points = np.asarray(offsets, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) <= 2:
        raise ValueError("offsets must have shape [K, 2] with K > 2")
    if not np.all(np.isfinite(points)):
        raise ValueError("offsets must be finite")
    if not np.isfinite(ridge) or ridge < 0 or not 0 < min_ratio <= 1:
        raise ValueError("require finite nonnegative ridge and min_ratio in (0, 1]")
    with np.errstate(over="ignore", invalid="ignore"):
        covariance = points.T @ points / len(points)
    if not np.all(np.isfinite(covariance)):
        raise ValueError("offset covariance is nonfinite")
    spectrum, axes = np.linalg.eigh(covariance)
    smallest, largest = spectrum
    ratio = float(smallest / largest) if largest > 0 else 0.0
    valid = ratio >= min_ratio
    normalized = np.zeros((len(points) + 1, 2), dtype=np.float64)
    if valid:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scale = np.sqrt(2 * (spectrum + ridge * np.mean(spectrum)))
            normalized[1:] = (points @ axes) / scale
        if not np.all(np.isfinite(scale)) or not np.all(np.isfinite(normalized)):
            raise ValueError("whitened coordinates are nonfinite")
    distances = np.linalg.norm(normalized[:, None] - normalized[None, :], axis=-1)
    return QueryPatch(distances, normalized[1:], valid, ratio)


def _distance_error(
    source_edges: _Float,
    target: _Float,
    left: _Index,
    right: _Index,
    order: _Index,
) -> float:
    return float(np.mean((source_edges - target[order[left], order[right]]) ** 2))


def _bounded(value: float) -> float:
    return value / (1 + value)


def compare_query_patches(
    source: QueryPatch, target: QueryPatch, exact_max_neighbors: int = 5
) -> PatchBounds:
    """Compare equal-order patches built by ``make_query_patch``.

    Grouped sorting separately relaxes root and nonroot edge bijections. The
    row assignment combines each root edge discrepancy with half the sorted
    nonroot incident discrepancy. For any permutation, each incident term
    lower-bounds its induced map. Summing counts nonroot edges twice, so the
    assignment optimum lower-bounds the unrelaxed objective. Its chosen
    permutation is also a feasible upper bound. The coordinate upper bound
    evaluates eight signed-permuted whitening frames by coordinate assignment,
    scoring each resulting feasible permutation with the original objective.

    All values use mean squared discrepancy over rooted edges, transformed by
    d/(1+d). The exact field exhaustively checks root-fixed permutations when
    K is at most exact_max_neighbors. A threshold of zero disables enumeration.
    Complexity is O(K^3) time and O(K^2) space excluding enumeration, which
    adds O(K! K^2) time. The bounds hold in real arithmetic. Computed values
    use float64 without directed rounding, so a numerical certificate should
    apply a stated tolerance to comparisons.
    """
    neighbors = len(source.whitened)
    if target.distances.shape != source.distances.shape or len(target.whitened) != neighbors:
        raise ValueError("source and target must have the same rooted patch order")
    if (
        not isinstance(exact_max_neighbors, (int, np.integer))
        or isinstance(exact_max_neighbors, (bool, np.bool_))
        or exact_max_neighbors < 0
    ):
        raise ValueError("exact_max_neighbors must be a nonnegative integer")
    if not source.valid or not target.valid:
        return PatchBounds(None, None, None, None, None, None)

    left, right = _edges(neighbors + 1)
    source_edges = source.distances[left, right]
    edge_count = len(source_edges)
    grouped_lower = float(np.mean((source._sorted_edges - target._sorted_edges) ** 2))
    root_cost = (source.distances[0, 1:, None] - target.distances[0, None, 1:]) ** 2
    row_cost = root_cost + 0.5 * _DISTANCE.cdist(
        source._sorted_incident, target._sorted_incident, metric="sqeuclidean"
    )
    rows, columns = _OPTIMIZE.linear_sum_assignment(row_cost)
    order = np.empty(neighbors + 1, dtype=np.int64)
    order[0] = 0
    order[rows + 1] = columns + 1
    row_lower = float(np.sum(row_cost[rows, columns]) / edge_count)
    row_upper = _distance_error(source_edges, target.distances, left, right, order)

    coordinate_upper = float("inf")
    for axes in ((0, 1), (1, 0)):
        permuted = target.whitened[:, axes]
        for signs in _SIGN_CHOICES:
            coordinate_cost = _DISTANCE.cdist(
                source.whitened, permuted * signs, metric="sqeuclidean"
            )
            rows, columns = _OPTIMIZE.linear_sum_assignment(coordinate_cost)
            order[rows + 1] = columns + 1
            value = _distance_error(source_edges, target.distances, left, right, order)
            coordinate_upper = min(coordinate_upper, value)

    exact = None
    if neighbors <= exact_max_neighbors:
        exact = min(
            _distance_error(
                source_edges, target.distances, left, right, np.array((0, *suffix), dtype=np.int64)
            )
            for suffix in permutations(range(1, neighbors + 1))
        )
    return PatchBounds(
        grouped_lower=_bounded(grouped_lower),
        row_lower=_bounded(row_lower),
        row_upper=_bounded(row_upper),
        coordinate_upper=_bounded(coordinate_upper),
        best_upper=_bounded(min(row_upper, coordinate_upper)),
        exact=_bounded(exact) if exact is not None else None,
    )
