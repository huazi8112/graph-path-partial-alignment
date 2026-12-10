"""Dense fixed-objective LAC reference using a compiled pair-distance kernel."""

from itertools import permutations

import numpy as np
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from paper2_alignment.lac_ot import AdaptivePatches
from paper2_alignment.local_geometry_ot import Array, bounded_cost


def dense_lac_cost(
    source: AdaptivePatches, target: AdaptivePatches, expression: Array, weight: float
) -> Array:
    """Return the frozen LAC cost on all source-target edges.

    Each patch contains dimensionless normalized distances in an array
    of shape [number of roots, patch order, patch order], with root index
    zero. Patch orders agree. Expression is a nonnegative finite matrix
    [source roots, target roots] already in cost units. Weight lies in
    [0, 1]. Both roots must pass the supplied covariance gate for the
    geometry term. The reference evaluates every root-fixed permutation
    on eligible edges and divides the minimum squared distance by the
    number of unordered patch edges before applying the frozen bound.

    Computation uses binary64. Cost equivalence is up to roundoff in
    the sum of squared differences. Invalid sizes, weights or costs
    raise ValueError. The returned matrix does not alias expression.
    """
    source_distances = np.asarray(source.distances, dtype=np.float64)
    target_distances = np.asarray(target.distances, dtype=np.float64)
    source_valid = source.valid
    target_valid = target.valid
    if (
        source_distances.ndim != 3
        or target_distances.ndim != 3
        or source_distances.shape[1:] != target_distances.shape[1:]
        or source_distances.shape[1] != source_distances.shape[2]
        or source_distances.shape[1] < 2
        or source_valid.shape != (len(source_distances),)
        or target_valid.shape != (len(target_distances),)
    ):
        raise ValueError("Require same-order rooted patch matrices and one gate per root.")
    result = np.array(expression, dtype=np.float64, copy=True)
    if not 0 <= weight <= 1 or (
        result.shape != (len(source_distances), len(target_distances))
        or not np.isfinite(result).all()
        or np.any(result < 0)
    ):
        raise ValueError("Require finite nonnegative expression costs and weight in [0, 1].")
    if weight == 0 or not source_valid.any() or not target_valid.any():
        return result

    x, y = source_distances[source_valid], target_distances[target_valid]
    if any(not np.isfinite(values).all() or np.any(values < 0) for values in (x, y)):
        raise ValueError("Eligible patches must have finite nonnegative distances.")
    order = x.shape[1]
    first, second = np.triu_indices(order, 1)
    flat_x = np.ascontiguousarray(x[:, first, second])
    best = np.full((len(x), len(y)), np.inf, dtype=np.float64)
    scratch = np.empty_like(best)
    for neighbors in permutations(range(1, order)):
        permutation = np.asarray((0, *neighbors))
        flat_y = np.ascontiguousarray(y[:, permutation[first], permutation[second]])
        cdist(flat_x, flat_y, metric="sqeuclidean", out=scratch)
        np.minimum(best, scratch, out=best)

    best /= len(first)
    eligible = np.ix_(source_valid, target_valid)
    result[eligible] = (1 - weight) * result[eligible] + weight * bounded_cost(best)
    return result
