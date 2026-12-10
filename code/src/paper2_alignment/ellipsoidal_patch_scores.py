"""Rooted patch scores for ellipsoidal neighborhoods and same-pool controls."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from paper2_alignment.ellipsoidal_neighborhoods import ellipsoidal_subsets, symmetric_convex_subsets
from paper2_alignment.local_geometry_ot import bounded_cost

_Float: TypeAlias = NDArray[np.float64]
_Index: TypeAlias = NDArray[np.int64]
_EPSILON = float(np.finfo(np.float64).eps)
_MAX_APPROXIMATE_PAIRS = 500_000
_MAX_DIRECT_PAIRS = 10_000
_IDEAL_SELECTORS = ("whole_pool_covariance", "min_determinant", "euclidean_ideal")
_FAMILY_SELECTORS = ("ellipsoidal", "symmetric_convex")
_ROOTED_METHODS = (
    *_FAMILY_SELECTORS,
    "unrestricted",
    *_IDEAL_SELECTORS,
    "frozen_lac",
    "frozen_lac_radial",
)


@dataclass(frozen=True)
class _Patch:
    """One observed root with a shared finite menu of normalized patches."""

    edges: _Float
    families: dict[str, _Index]
    family_sizes: dict[str, int]
    selector_rows: dict[str, int]
    selector_subsets: dict[str, tuple[int, ...] | None]
    frozen_edges: _Float
    frozen_radii: _Float
    frozen_ratio: float


@lru_cache(maxsize=8)
def _edge_permutations(k: int) -> _Index:
    first, second = np.triu_indices(k + 1, 1)
    lookup = np.zeros((k + 1, k + 1), dtype=np.int64)
    lookup[first, second] = lookup[second, first] = np.arange(len(first))
    orders = np.asarray([(0, *order) for order in permutations(range(1, k + 1))])
    return lookup[orders[:, first], orders[:, second]]


def _edges(normalized: _Float) -> _Float:
    """Flatten each rooted distance matrix with the fixed root in row zero."""
    rooted = np.pad(normalized, ((0, 0), (1, 0), (0, 0)))
    first, second = np.triu_indices(rooted.shape[1], 1)
    return np.linalg.norm(rooted[:, first] - rooted[:, second], axis=-1)


def _spectrally_full_rank(singular_values: _Float, size: int) -> NDArray[np.bool_]:
    return singular_values[..., 1] > size * _EPSILON * singular_values[..., 0]


def _frozen_edges(offsets: _Float, ridge: float, min_ratio: float) -> tuple[_Float, _Float, float]:
    covariance = offsets.T @ offsets / len(offsets)
    spectrum, axes = np.linalg.eigh(covariance)
    ratio = float(spectrum[0] / spectrum[1]) if spectrum[1] > 0 else 0.0
    if ratio < min_ratio:
        return np.empty((0, len(offsets) * (len(offsets) + 1) // 2)), np.empty(0), ratio
    normalized = (offsets @ axes) / np.sqrt(2 * (spectrum + ridge * spectrum.mean()))
    return _edges(normalized[None]), np.sort(np.linalg.norm(normalized, axis=1)), ratio


def _prepare_patch(
    offsets: _Float, k: int, ridge: float, min_ratio: float, subsets: _Index
) -> _Patch:
    chosen = offsets[subsets]
    left_vectors, singular_values, _ = np.linalg.svd(chosen, full_matrices=False)
    valid = _spectrally_full_rank(singular_values, k)
    # If X = U Σ Vᵀ, whitening the rooted second moment leaves sqrt(K/2) U.
    edges = _edges(np.sqrt(k / 2) * left_vectors[valid])
    subset_index = {tuple(values): row for row, values in enumerate(subsets.tolist())}
    descriptor_index = np.full(len(subsets), -1, dtype=np.int64)
    descriptor_index[valid] = np.arange(np.count_nonzero(valid))

    subset_families = {
        "ellipsoidal": ellipsoidal_subsets(offsets, k),
        "symmetric_convex": symmetric_convex_subsets(offsets, k),
    }
    families = {
        name: np.array(
            [
                descriptor_index[subset_index[subset]]
                for subset in family
                if valid[subset_index[subset]]
            ],
            dtype=np.int64,
        )
        for name, family in subset_families.items()
    }
    whole_left, whole_singular, _ = np.linalg.svd(offsets, full_matrices=False)
    whole_selection = None
    if _spectrally_full_rank(whole_singular, len(offsets)):
        leverage = np.sum(whole_left**2, axis=1)
        nearest = np.argsort(leverage, kind="stable")[:k]
        whole_selection = tuple(sorted(nearest.tolist()))

    centered = chosen - chosen.mean(axis=1, keepdims=True)
    centered_singular = np.linalg.svd(centered, compute_uv=False)
    # The product of singular values orders determinants without squaring them.
    min_determinant = int(np.argmin(np.prod(centered_singular, axis=1)))
    selectors = {
        "whole_pool_covariance": whole_selection,
        "min_determinant": tuple(subsets[min_determinant].tolist()),
        "euclidean_ideal": tuple(range(k)),
    }
    selector_rows = {
        name: int(descriptor_index[subset_index[subset]]) if subset is not None else -1
        for name, subset in selectors.items()
    }
    frozen_edges, frozen_radii, ratio = _frozen_edges(offsets[:k], ridge, min_ratio)
    return _Patch(
        edges,
        families,
        {name: len(family) for name, family in subset_families.items()},
        selector_rows,
        selectors,
        frozen_edges,
        frozen_radii,
        ratio,
    )


def _permutation_costs(source: _Float, target: _Float, permutations: _Index) -> _Float:
    """Compute exact finite-menu minimum over root-fixed permutations per subset pair."""
    n_source, n_edges = source.shape
    n_target = len(target)
    result = np.empty((n_source, n_target), dtype=np.float64)
    if result.size == 0:
        return result
    n_permutations = len(permutations)
    source_norm = np.sum(source**2, axis=1)
    target_norm = np.sum(target**2, axis=1)
    batch = max(1, _MAX_APPROXIMATE_PAIRS // (n_source * n_permutations))
    for start in range(0, n_target, batch):
        stop = min(start + batch, n_target)
        target_permuted = target[start:stop, permutations]
        norm_sum = source_norm[:, None] + target_norm[None, start:stop]
        dots = source @ target_permuted.reshape(-1, n_edges).T
        approximate = norm_sum[:, :, None] - 2 * dots.reshape(n_source, -1, n_permutations)
        minima = approximate.min(axis=2, keepdims=True)
        # Re-evaluate near minimizers directly to avoid cancellation for exact matches.
        error_bound = 64 * _EPSILON * n_edges * norm_sum[:, :, None]
        row, column, permutation = np.nonzero(approximate <= minima + error_bound)
        exact = np.full(norm_sum.shape, np.inf)
        for lower in range(0, len(row), _MAX_DIRECT_PAIRS):
            part = slice(lower, lower + _MAX_DIRECT_PAIRS)
            x, y, p = row[part], column[part], permutation[part]
            difference = source[x] - target_permuted[y, p]
            np.minimum.at(exact, (x, y), np.mean(difference**2, axis=1))
        result[:, start:stop] = exact
    return result


def score_block(
    pools: _Float,
    k: int,
    ridge: float,
    min_ratio: float,
) -> tuple[dict[str, _Float], dict[str, object]]:
    """Score all four cross-view edges in a two-root patch block.

    Pools have shape `[2 views, 2 observed roots, M, 2]` and contain neighbor
    offsets from each root in increasing Euclidean distance order. Matrices
    have shape `[2 source roots, 2 target roots]`. Rooted discrepancy arms
    report dimensionless d/(1+d). Raw Hungarian reports mean squared distance
    between offsets in the common coordinate frame.

    An undefined rooted comparison yields NaN. Diagnostics give admissible and
    full-rank family sizes, selections as pool row IDs, and frozen rank checks.
    """
    pools = np.asarray(pools, dtype=np.float64)
    if pools.ndim != 4 or pools.shape[:2] != (2, 2) or pools.shape[3] != 2:
        raise ValueError("Expected pools [2 views, 2 roots, M offsets, 2 coordinates].")
    if not np.isfinite(pools).all():
        raise ValueError("Patch offsets must be finite.")
    if (
        not isinstance(k, (int, np.integer))
        or not 2 < k <= pools.shape[2]
        or not np.isfinite(ridge)
        or ridge < 0
        or not 0 < min_ratio <= 1
    ):
        raise ValueError("Require 2 < K <= M, finite nonnegative ridge and 0 < min_ratio <= 1.")

    subsets = np.array(list(combinations(range(pools.shape[2]), k)), dtype=np.int64)
    orders = _edge_permutations(k)
    patches = [
        [_prepare_patch(offsets, k, ridge, min_ratio, subsets) for offsets in view]
        for view in pools
    ]
    scores = {
        name: np.full((2, 2), np.nan) for name in (*_ROOTED_METHODS, "raw_euclidean_hungarian")
    }
    optimizer = importlib.import_module("scipy.optimize")
    for i, source in enumerate(patches[0]):
        for j, target in enumerate(patches[1]):
            costs = _permutation_costs(source.edges, target.edges, orders)
            if costs.size:
                scores["unrestricted"][i, j] = costs.min()
                for name in _FAMILY_SELECTORS:
                    left_family, right_family = source.families[name], target.families[name]
                    if left_family.size and right_family.size:
                        scores[name][i, j] = costs[np.ix_(left_family, right_family)].min()
                for name in _IDEAL_SELECTORS:
                    left, right = source.selector_rows[name], target.selector_rows[name]
                    if left >= 0 and right >= 0:
                        scores[name][i, j] = costs[left, right]
            if source.frozen_edges.size and target.frozen_edges.size:
                scores["frozen_lac"][i, j] = _permutation_costs(
                    source.frozen_edges, target.frozen_edges, orders
                )[0, 0]
                scores["frozen_lac_radial"][i, j] = np.mean(
                    (source.frozen_radii - target.frozen_radii) ** 2
                )
            raw = np.sum((pools[0, i, :, None] - pools[1, j, None]) ** 2, axis=2)
            rows, columns = optimizer.linear_sum_assignment(raw)
            scores["raw_euclidean_hungarian"][i, j] = np.mean(raw[rows, columns])

    diagnostics: dict[str, object] = {
        "unrestricted_valid_family_sizes": [
            [len(patch.edges) for patch in view] for view in patches
        ],
        "frozen_lac_valid": [[bool(patch.frozen_edges.size) for patch in view] for view in patches],
        "frozen_lac_eigen_ratios": [[patch.frozen_ratio for patch in view] for view in patches],
        "selected_subsets": [[patch.selector_subsets for patch in view] for view in patches],
        "selected_valid": [
            [{name: row >= 0 for name, row in patch.selector_rows.items()} for patch in view]
            for view in patches
        ],
    }
    for name in _FAMILY_SELECTORS:
        diagnostics[f"{name}_family_sizes"] = [
            [patch.family_sizes[name] for patch in view] for view in patches
        ]
        diagnostics[f"{name}_valid_family_sizes"] = [
            [len(patch.families[name]) for patch in view] for view in patches
        ]
    for name in _ROOTED_METHODS:
        scores[name] = bounded_cost(scores[name])
    return scores, diagnostics
