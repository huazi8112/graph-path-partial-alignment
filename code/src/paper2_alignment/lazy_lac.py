"""Lazy exact-permutation scoring for the frozen equal-capacity LAC objective."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from paper2_alignment.lac_ot import AdaptivePatches
from paper2_alignment.local_geometry_ot import bounded_cost

_Float: TypeAlias = NDArray[np.float64]
_Index: TypeAlias = NDArray[np.int64]
_Bool: TypeAlias = NDArray[np.bool_]
_EPS = float(np.finfo(np.float64).eps)
_MAX_FLOAT = float(np.finfo(np.float64).max)
_QUERY_FLOATS = 1_000_000


@dataclass(frozen=True)
class LazyLACResult:
    """One optimal hard plan and the numerical lower-bound/evaluation record."""

    rows: _Index
    columns: _Index
    objective: float
    lower_objective: float
    initial_lower_objective: float
    full_evaluations: int
    eligible_edges: int
    solves: int
    fallback: bool
    fallback_edges: int
    guard: float
    minimum_checked_slack: float | None

    @property
    def pairs(self) -> tuple[tuple[int, int], ...]:
        """Report selected edges in source-row order."""
        return tuple(zip(self.rows.tolist(), self.columns.tolist()))


def _budget(q: int, n: int, m: int) -> int:
    if (
        not isinstance(q, (int, np.integer))
        or isinstance(q, (bool, np.bool_))
        or not 0 <= q <= min(n, m)
    ):
        raise ValueError("Require integer q with 0 <= q <= min(n_source, n_target).")
    return int(q)


def fixed_cardinality_assignment(cost: _Float, q: int) -> tuple[_Index, _Index]:
    """Minimize the sum of exactly q entries in a finite nonnegative cost matrix.

    Append n_source-q interchangeable negative-cost dummy columns. Every
    dummy is used at an optimum because real costs are nonnegative, and
    their sum is constant among such assignments. Return source and target
    indices, source-ordered, as int64 arrays. Arbitrary tied minima are allowed.
    """
    matrix = np.asarray(cost, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("Expected a finite nonnegative cost matrix [n, m].")
    n, m = matrix.shape
    q = _budget(q, n, m)
    if q == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    padded = np.concatenate((matrix, np.full((n, n - q), -1.0)), axis=1) if n > q else matrix
    optimizer = importlib.import_module("scipy.optimize")
    rows, columns = optimizer.linear_sum_assignment(padded)
    real = columns < m
    if len(rows) != n or np.count_nonzero(real) != q:
        raise RuntimeError("Padded assignment failed to return the fixed cardinality.")
    return np.asarray(rows[real], dtype=np.int64), np.asarray(columns[real], dtype=np.int64)


def _distances(values: _Float) -> _Float:
    result = np.asarray(values, dtype=np.float64)
    if (
        result.ndim != 3
        or result.shape[1] < 2
        or result.shape[2] != result.shape[1]
        or not np.isfinite(result).all()
        or np.any(result < 0)
        or not np.array_equal(result, result.swapaxes(1, 2))
    ):
        raise ValueError("Expected finite symmetric nonnegative rooted distances [n, K+1, K+1].")
    return result


def _edge_vectors(distances: _Float) -> _Float:
    i, j = np.triu_indices(distances.shape[1], 1)
    return np.ascontiguousarray(distances[:, i, j])


def rooted_edge_vectors(distances: _Float) -> _Float:
    """Return rooted upper-triangle distances [n, edges], with root edges first."""
    return _edge_vectors(_distances(distances))


@lru_cache(maxsize=8)
def _permutation_indices(order: int) -> tuple[_Index, _Index]:
    i, j = np.triu_indices(order, 1)
    vertex_orders = np.array(
        [(0, *suffix) for suffix in permutations(range(1, order))], dtype=np.int64
    )
    return vertex_orders[:, i], vertex_orders[:, j]


def permuted_edge_vectors(distances: _Float) -> _Float:
    """Return [K!, n, edges] vectors in frozen root-fixed permutation order."""
    matrix = _distances(distances)
    i, j = _permutation_indices(matrix.shape[1])
    return np.ascontiguousarray(matrix[:, i, j].transpose(1, 0, 2))


def queried_geometry_costs(
    source_edges: _Float,
    target_permutations: _Float,
    rows: _Index,
    columns: _Index,
) -> _Float:
    """Return frozen bounded geometry costs for the listed source/target edges.

    The source matrix is [n, edges] and target permutations are
    [K!, m, edges], with the shared frozen edge ordering. Row/column
    arrays are equally sized integer vectors. Only these pairs are evaluated.
    """
    left, right = np.asarray(source_edges), np.asarray(target_permutations)
    rows, columns = np.asarray(rows), np.asarray(columns)
    if (
        left.ndim != 2
        or right.ndim != 3
        or right.shape[0] == 0
        or left.shape[1] == 0
        or left.shape[1] != right.shape[2]
        or rows.ndim != 1
        or rows.shape != columns.shape
        or rows.dtype.kind not in "iu"
        or columns.dtype.kind not in "iu"
        or np.any((rows < 0) | (rows >= len(left)))
        or np.any((columns < 0) | (columns >= right.shape[1]))
    ):
        raise ValueError("Queried indices and the rooted edge vectors are incompatible.")
    costs = np.empty(len(rows), dtype=np.float64)
    batch = max(1, _QUERY_FLOATS // (right.shape[0] * right.shape[2]))
    for start in range(0, len(rows), batch):
        part = slice(start, start + batch)
        targets = np.ascontiguousarray(right[:, columns[part]])
        difference = left[rows[part]][None] - targets
        costs[part] = np.min(np.mean(difference**2, axis=2), axis=0)
    return bounded_cost(costs)


def _sorted_vectors(vectors: _Float, neighbors: int, grouped: bool) -> _Float:
    if grouped:
        return np.concatenate(
            (np.sort(vectors[:, :neighbors], axis=1), np.sort(vectors[:, neighbors:], axis=1)),
            axis=1,
        )
    return np.sort(vectors, axis=1)


def _lower_inputs(
    source: AdaptivePatches,
    target: AdaptivePatches,
    expression: _Float,
    weight: float,
    grouped: bool,
) -> tuple[_Float, _Float, _Float, _Bool, float]:
    x, y = _distances(source.distances), _distances(target.distances)
    expr = np.asarray(expression, dtype=np.float64)
    sx, sy = source.valid, target.valid
    if x.shape[1:] != y.shape[1:] or sx.shape != (len(x),) or sy.shape != (len(y),):
        raise ValueError("The two rooted patch batches must have equal order and aligned validity.")
    if expr.shape != (len(x), len(y)) or not np.isfinite(expr).all() or np.any(expr < 0):
        raise ValueError(
            "Expression must be finite, nonnegative and align with both patch batches."
        )
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("The LAC geometry weight must be in [0, 1].")
    eligible = sx[:, None] & sy[None, :]
    source_edges = _edge_vectors(x)
    if not np.any(eligible) or weight == 0:
        return expr.copy(), source_edges, y, eligible, 0.0

    edge_count = source_edges.shape[1]
    max_distance = max(float(np.max(x)), float(np.max(y)))
    if max_distance > np.sqrt(_MAX_FLOAT / (16 * edge_count)):
        raise ValueError("Rooted distances exceed the safe squared-discrepancy range.")
    source_sorted = _sorted_vectors(source_edges, x.shape[1] - 1, grouped)
    target_sorted = _sorted_vectors(_edge_vectors(y), y.shape[1] - 1, grouped)
    left_norm = np.sum(source_sorted**2, axis=1)
    right_norm = np.sum(target_sorted**2, axis=1)
    raw = left_norm[:, None] + right_norm[None, :] - 2 * (source_sorted @ target_sorted.T)
    geom = bounded_cost(np.maximum(raw / edge_count, 0.0))
    mixed = (1 - weight) * expr + weight * geom
    # Dot products and the exact squared-difference mean use different
    # operation orders. Subtract a scale- and edge-count-dependent buffer.
    scale = max(1.0, float(np.max(expr)), max_distance**2)
    guard = max(256, 32 * edge_count) * _EPS * scale
    lower = np.where(eligible, np.maximum(mixed - guard, 0.0), expr)
    return lower, source_edges, y, eligible, guard


def lac_assignment_lower_bound(
    source: AdaptivePatches,
    target: AdaptivePatches,
    expression: _Float,
    weight: float,
    *,
    grouped: bool = True,
) -> tuple[_Float, _Bool, float]:
    """Return guarded fused lower costs, frozen eligibility and numeric buffer.

    The grouped relaxation compares sorted root-incident and nonroot edges
    separately. The ungrouped ablation allows arbitrary permutations of
    the complete edge vector. In either case rearrangement bounds the
    squared cost of every actual rooted vertex permutation.
    """
    lower, _, _, eligible, guard = _lower_inputs(source, target, expression, weight, grouped)
    return lower, eligible, guard


def lazy_lac_assignment(
    source: AdaptivePatches,
    target: AdaptivePatches,
    expression: _Float,
    weight: float,
    q: int,
    *,
    grouped: bool = True,
    max_passes: int = 64,
) -> LazyLACResult:
    """Solve fixed-cardinality LAC with exact scores evaluated on demand.

    The cost model is frozen LAC with externally supplied q and equal
    capacities, expressed as the sum over q selected edges. Solve on the
    current lower/exact matrix, evaluate only unknown edges in the selected
    plan, and repeat until every selected edge is known. If an unresolved
    assignment reaches max_passes, evaluate every remaining eligible edge
    and solve once more. The final mixed objective is a lower bound, and
    agrees with the selected plan's exact cost at termination. Guards and
    observed slack document floating-point checks; this is not interval arithmetic.
    """
    if (
        not isinstance(max_passes, (int, np.integer))
        or isinstance(max_passes, (bool, np.bool_))
        or max_passes < 0
    ):
        raise ValueError("The pass limit must be a nonnegative integer.")
    mixed, source_edges, target_distances, eligible, guard = _lower_inputs(
        source, target, expression, weight, grouped
    )
    expr = np.asarray(expression, dtype=np.float64)
    q = _budget(q, *mixed.shape)
    eligible_count = int(np.count_nonzero(eligible))
    if q == 0:
        rows, columns = fixed_cardinality_assignment(mixed, q)
        return LazyLACResult(
            rows, columns, 0.0, 0.0, 0.0, 0, eligible_count, 0, False, 0, guard, None
        )

    known = ~eligible if weight != 0 else np.ones_like(eligible)
    target_permutations: _Float | None = None
    minimum_slack: float | None = None
    first_objective: float | None = None
    solves = evaluations = fallback_edges = 0
    while True:
        rows, columns = fixed_cardinality_assignment(mixed, q)
        solves += 1
        objective = float(np.sum(mixed[rows, columns]))
        if first_objective is None:
            first_objective = objective
        unknown = ~known[rows, columns]
        if not np.any(unknown):
            return LazyLACResult(
                rows,
                columns,
                objective,
                objective,
                first_objective,
                evaluations,
                eligible_count,
                solves,
                fallback_edges > 0,
                fallback_edges,
                guard,
                minimum_slack,
            )
        if solves >= max_passes:
            query_rows, query_cols = np.nonzero(~known)
            fallback_edges = len(query_rows)
        else:
            query_rows, query_cols = rows[unknown], columns[unknown]
        if target_permutations is None:
            target_permutations = permuted_edge_vectors(target_distances)
        geometry = queried_geometry_costs(source_edges, target_permutations, query_rows, query_cols)
        exact = (1 - weight) * expr[query_rows, query_cols] + weight * geometry
        slack = float(np.min(exact - mixed[query_rows, query_cols]))
        if not np.isfinite(slack) or slack < 0:
            raise RuntimeError("A queried LAC cost fell below its guarded lower bound.")
        minimum_slack = slack if minimum_slack is None else min(minimum_slack, slack)
        mixed[query_rows, query_cols] = exact
        known[query_rows, query_cols] = True
        evaluations += len(query_rows)
