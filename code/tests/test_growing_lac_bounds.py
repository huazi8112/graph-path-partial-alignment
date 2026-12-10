from itertools import permutations
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from paper2_alignment.growing_lac_bounds import PatchBounds, compare_query_patches, make_query_patch
from paper2_alignment.lac_ot import covariance_patches

_Float: TypeAlias = NDArray[np.float64]


def _enumerated_cost(source: _Float, target: _Float) -> float:
    # Independent per-edge objective, including the fixed virtual root.
    order = len(source)
    edge_count = order * (order - 1) // 2
    raw = min(
        sum(
            float(source[i, j] - target[assignment[i], assignment[j]]) ** 2
            for i in range(order)
            for j in range(i)
        )
        / edge_count
        for assignment in ((0, *suffix) for suffix in permutations(range(1, order)))
    )
    return raw / (1 + raw)


def test_distances_and_spectral_gate_agree_with_frozen_lac() -> None:
    offsets = np.array([[-3.0, -1], [-1, 2], [0, -2], [2, 1], [4, 3]])
    coords = np.vstack((np.zeros(2), offsets))
    ridge = 0.02
    threshold = 1e-8
    frozen = covariance_patches(coords, len(offsets), ridge, threshold)
    query = make_query_patch(coords[frozen.members[0, 1:]], ridge, threshold)
    assert query.valid
    assert query.eigenvalue_ratio == pytest.approx(frozen.eigen_ratio[0])
    np.testing.assert_allclose(query.distances, frozen.distances[0], atol=1e-14)
    np.testing.assert_allclose(query.distances[0, 1:], np.linalg.norm(query.whitened, axis=1))


def test_six_vertex_strict_row_lower_witness() -> None:
    source = make_query_patch(np.array([[-3.0, -1], [-1, 2], [0, -2], [2, 1], [4, 3]]), 0.02, 1e-8)
    target = make_query_patch(np.array([[-2.0, -2], [-1, 3], [1, -2], [3, 1], [3, 4]]), 0.02, 1e-8)
    result = compare_query_patches(source, target)
    assert result.grouped_lower == pytest.approx(0.008334784554051731)
    assert result.row_lower == pytest.approx(0.03723895212562063)
    assert result.exact == pytest.approx(0.05137092251195686)
    assert result.best_upper == pytest.approx(_enumerated_cost(source.distances, target.distances))


@pytest.mark.parametrize("neighbors", [3, 4, 5, 6])
def test_bounds_enclose_independent_enumeration(neighbors: int) -> None:
    generator = np.random.default_rng(20261112 + neighbors)
    for _ in range(3):
        source, target = (
            make_query_patch(generator.normal(size=(neighbors, 2)), 0.03, 1e-8) for _ in range(2)
        )
        scores = compare_query_patches(source, target, exact_max_neighbors=6)
        assert scores.grouped_lower is not None
        assert scores.row_lower is not None
        assert scores.row_upper is not None
        assert scores.coordinate_upper is not None
        assert scores.best_upper is not None
        exact = _enumerated_cost(source.distances, target.distances)
        assert scores.exact == pytest.approx(exact, abs=1e-14)
        assert scores.grouped_lower <= scores.row_lower + 1e-14
        assert scores.row_lower <= exact + 1e-14
        assert exact <= scores.best_upper + 1e-14
        assert scores.best_upper == min(scores.row_upper, scores.coordinate_upper)


def test_default_disables_large_exact_and_keeps_rigid_relabeling_cost_zero() -> None:
    offsets = np.array([[-3.0, -1], [-1, 2], [0, -2], [2, 1], [4, 3], [1, 1]])
    source = make_query_patch(offsets, 0.02, 1e-8)
    target = make_query_patch(offsets[[2, 0, 3, 5, 1, 4]][:, ::-1], 0.02, 1e-8)
    scores = compare_query_patches(source, target)
    assert scores.exact is None
    assert scores.grouped_lower == pytest.approx(0, abs=1e-14)
    assert scores.row_lower == pytest.approx(0, abs=1e-14)
    assert scores.coordinate_upper == pytest.approx(0, abs=1e-14)


def test_invalid_gate_and_invalid_shapes_are_explicit() -> None:
    singular = make_query_patch(np.array([[1.0, 1], [2, 2], [-1, -1]]), 0.5, 1e-8)
    assert not singular.valid
    assert singular.eigenvalue_ratio == pytest.approx(0)
    np.testing.assert_array_equal(singular.distances, np.zeros((4, 4)))
    assert compare_query_patches(singular, singular) == PatchBounds(*([None] * 6))
    valid = make_query_patch(np.array([[1.0, 0], [0, 1], [1, 1], [-2, 0]]), 0.01, 1e-8)
    with pytest.raises(ValueError, match="same rooted patch order"):
        compare_query_patches(singular, valid)
    with pytest.raises(ValueError, match="nonnegative integer"):
        compare_query_patches(valid, valid, -1)
    with pytest.raises(ValueError, match="shape"):
        make_query_patch(np.ones((2, 2)), 0.02, 1e-8)
    with pytest.raises(ValueError, match="finite"):
        make_query_patch(np.full((3, 2), np.nan), 0.02, 1e-8)
    with pytest.raises(ValueError, match="min_ratio"):
        make_query_patch(np.ones((3, 2)), 0.02, 0)
