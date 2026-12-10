from itertools import combinations, permutations

import numpy as np
import pytest
from numpy.typing import NDArray

from paper2_alignment.ellipsoidal_patch_scores import score_block
from paper2_alignment.lac_ot import covariance_patches
from paper2_alignment.local_geometry_ot import Neighborhoods, geometry_costs


def _sort_offsets(pools: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(np.linalg.norm(pools, axis=-1), axis=-1, kind="stable")
    return np.take_along_axis(pools, order[..., None], axis=-2)


def _affine_fixture() -> NDArray[np.float64]:
    source = np.array(
        [
            [[1.0, 0.1], [0.3, 1.1], [-0.4, 1.4], [2.0, -0.2], [-2.2, -1.4]],
            [[0.7, -0.6], [-0.2, 0.9], [1.3, 1.5], [0.2, -1.8], [-2.5, -0.4]],
        ]
    )
    target = np.stack(
        (
            source[1] @ np.array([[0.5, 0.8], [1.3, -0.2]]),
            source[0] @ np.array([[4.0, 1.2], [0.0, 0.4]]),
        )
    )
    return _sort_offsets(np.stack((source, target)))


def _ideal_distances(offsets: NDArray[np.float64]) -> NDArray[np.float64]:
    rooted = np.vstack((np.zeros((1, 2)), offsets))
    differences = rooted[:, None] - rooted[None]
    inverse_covariance = np.linalg.inv(offsets.T @ offsets / len(offsets))
    return np.sqrt(np.einsum("ijd,de,ije->ij", differences, inverse_covariance, differences) / 2)


def test_affine_matching_and_same_information_inequalities() -> None:
    scores, diagnostics = score_block(_affine_fixture(), 3, 1e-5, 1e-4)
    assert set(scores) == {
        "ellipsoidal",
        "symmetric_convex",
        "unrestricted",
        "whole_pool_covariance",
        "min_determinant",
        "euclidean_ideal",
        "frozen_lac",
        "frozen_lac_radial",
        "raw_euclidean_hungarian",
    }
    assert diagnostics["ellipsoidal_family_sizes"] == [
        diagnostics["ellipsoidal_family_sizes"][1][::-1],  # type: ignore[index]
        diagnostics["ellipsoidal_family_sizes"][0][::-1],  # type: ignore[index]
    ]
    for method in (
        "ellipsoidal",
        "symmetric_convex",
        "unrestricted",
        "whole_pool_covariance",
        "min_determinant",
    ):
        assert np.max(scores[method][[0, 1], [1, 0]]) < 1e-25
        assert np.min(scores[method].diagonal()) > 1e-7
        assert np.all(scores["unrestricted"] <= scores[method] + 1e-15)
    assert np.all(scores["symmetric_convex"] <= scores["ellipsoidal"] + 1e-15)
    assert np.min(scores["raw_euclidean_hungarian"][[0, 1], [1, 0]]) > 0.0


def test_unrestricted_and_raw_scores_match_independent_enumeration() -> None:
    pools = _affine_fixture()
    scores, _ = score_block(pools, 3, 1e-5, 1e-4)
    first, second = np.triu_indices(4, 1)
    subsets = [list(choice) for choice in combinations(range(pools.shape[2]), 3)]
    left, right = pools[0, 0], pools[1, 0]
    source_distances = [_ideal_distances(left[subset]) for subset in subsets]
    target_distances = [_ideal_distances(right[subset]) for subset in subsets]
    orders = [np.array([0, *order]) for order in permutations((1, 2, 3))]
    exact = min(
        float(np.mean((source[first, second] - target[order[first], order[second]]) ** 2))
        for source in source_distances
        for target in target_distances
        for order in orders
    )
    assert scores["unrestricted"][0, 0] == pytest.approx(exact / (1 + exact), abs=1e-14)
    exact_raw = min(
        float(np.sum((left - right[list(order)]) ** 2) / len(left))
        for order in permutations(range(len(left)))
    )
    assert scores["raw_euclidean_hungarian"][0, 0] == pytest.approx(exact_raw)


def test_frozen_lac_matches_existing_p10_code() -> None:
    pools = _affine_fixture()
    k, ridge, min_ratio = 3, 1e-5, 1e-4
    scores, _ = score_block(pools, k, ridge, min_ratio)
    neighborhoods = []
    for view in pools:
        distances = np.array(
            [
                covariance_patches(
                    np.vstack((np.zeros((1, 2)), offsets)), k, ridge, min_ratio
                ).distances[0]
                for offsets in view
            ]
        )
        neighborhoods.append(Neighborhoods(np.zeros((2, k + 1), dtype=np.int64), distances))
    radial, full = geometry_costs(*neighborhoods)
    np.testing.assert_allclose(scores["frozen_lac"], full, atol=1e-15)
    np.testing.assert_allclose(scores["frozen_lac_radial"], radial, atol=1e-15)


def test_rank_deficiency_remains_visible() -> None:
    pools = _affine_fixture()
    pools[0, 0, :, 0] = np.arange(1.0, 6.0)
    pools[0, 0, :, 1] = 0.0
    scores, diagnostics = score_block(pools, 3, 1e-5, 1e-4)
    for method, matrix in scores.items():
        assert np.isfinite(matrix[1]).all()
        assert (
            np.isfinite(matrix[0]) if method == "raw_euclidean_hungarian" else np.isnan(matrix[0])
        ).all()
    assert diagnostics["unrestricted_valid_family_sizes"] == [[0, 10], [10, 10]]
    assert diagnostics["frozen_lac_valid"] == [[False, True], [True, True]]
