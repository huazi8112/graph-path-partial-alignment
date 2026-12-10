"""Finite hard-candidate symmetry witnesses; no alignment solver or data labels."""

from __future__ import annotations

from itertools import combinations, permutations
from typing import Iterator, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
Assignment: TypeAlias = tuple[tuple[int, ...], tuple[int, ...]]


def regular_observation(n: int, contrast: float, bandwidth: float) -> tuple[FloatArray, FloatArray]:
    """Return exact dihedral-invariant distances and a positive directed cycle kernel.

    Integer cyclic separation makes reflection and rotation equality bit-exact.
    This is a synthetic finite graph, not a measured tissue manifold.
    """
    if not 3 <= n <= 6 or not 0 < contrast < 1 or bandwidth <= 0:
        raise ValueError("Expected n=3..6, contrast in (0,1), positive bandwidth.")
    indices = np.arange(n)
    separation = np.abs(indices[:, None] - indices[None, :])
    separation = np.minimum(separation, n - separation)
    distance = 2 * np.sin(np.pi * separation / n)
    symmetric = np.exp(-(distance**2) / (2 * bandwidth**2))
    np.fill_diagonal(symmetric, 0)
    skew = np.zeros((n, n))
    skew[indices, (indices + 1) % n] = 1
    skew[(indices + 1) % n, indices] = -1
    return distance, symmetric * (1 + contrast * skew)


def assignments(n: int, k: int) -> Iterator[Assignment]:
    """Enumerate unknown source support and all target injections, without duplicates."""
    if not 1 <= k <= n <= 6:
        raise ValueError("Expected 1 <= k <= n <= 6.")
    for source in combinations(range(n), k):
        for target in permutations(range(n), k):
            yield source, target


def hard_plan(n: int, source: tuple[int, ...], target: tuple[int, ...]) -> FloatArray:
    """Put mass 1/n on each assigned pair; total mass is k/n, capacities 1/n."""
    if (
        len(source) != len(target)
        or not source
        or len(set(source)) != len(source)
        or len(set(target)) != len(target)
    ):
        raise ValueError("Expected nonempty one-to-one assignment.")
    if min(source + target) < 0 or max(source + target) >= n:
        raise ValueError("Assignment index outside graph.")
    plan = np.zeros((n, n))
    plan[list(source), list(target)] = 1 / n
    return plan


def allows_anchors(assignment: Assignment, anchors: tuple[tuple[int, int], ...]) -> bool:
    """Hard anchors require each specified pair to be matched, including its support."""
    mapping = dict(zip(*assignment))
    return all(mapping.get(source) == target for source, target in anchors)


def direct_cost(
    assignment: Assignment,
    source_distance: FloatArray,
    target_distance: FloatArray,
    source_kernel: FloatArray,
    target_kernel: FloatArray,
    geometry_weight: float,
    relation_weight: float,
) -> tuple[float, float, float]:
    """Evaluate normalized geometry and relation costs on the active k-by-k pairs.

    Constant original attributes give zero feature cost. Normalization by m^2
    cancels the 1/n^2 pair masses, leaving a mean over k^2 ordered edges.
    """
    source, target = assignment
    if len(source) != len(target) or not source:
        raise ValueError("Empty or mismatched assignment.")
    geometry = geometry_weight * float(
        np.mean(
            (source_distance[np.ix_(source, source)] - target_distance[np.ix_(target, target)]) ** 2
        )
    )
    relation = relation_weight * float(
        np.mean(
            (source_kernel[np.ix_(source, source)] - target_kernel[np.ix_(target, target)]) ** 2
        )
    )
    return geometry + relation, geometry, relation
