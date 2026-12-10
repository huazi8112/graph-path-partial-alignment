"""Deterministic small all-cell coarsening references, without real inputs."""

import json
import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.merfish_spatial_atoms import AtomSlice, atom_costs, build_spatial_atoms


def _corners() -> np.ndarray:
    return np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])


def test_exact_fps_coordinate_ties_and_voronoi_lowest_anchor_index() -> None:
    points = _corners()
    counts = csr_matrix(np.array([[1, 0], [0, 2], [3, 0], [0, 4]], dtype=np.int64))
    atoms = build_spatial_atoms(points, counts, 2)
    np.testing.assert_array_equal(atoms.anchor_rows, [3, 0])
    # Both other corners are exactly equally far from the two anchors.
    np.testing.assert_array_equal(atoms.cluster_ids, [1, 0, 0, 0])
    np.testing.assert_allclose(atoms.coordinates, [[-1 / 3, -1 / 3], [1, 1]])
    np.testing.assert_array_equal(atoms.counts.toarray(), [[3, 6], [1, 0]])
    np.testing.assert_array_equal(atoms.capacities, [0.75, 0.25])
    assert atoms.diagnostics["anchor_covering_radius"] == 2
    assert atoms.diagnostics["cluster_mean_max_error"] == pytest.approx(math.sqrt(20) / 3)
    assert atoms.diagnostics["cluster_mean_rms_error"] == pytest.approx(math.sqrt(4 / 3))
    assert (
        atoms.diagnostics["gene_totals_before"] == atoms.diagnostics["gene_totals_after"] == [4, 6]
    )
    assert json.loads(json.dumps(atoms.diagnostics, allow_nan=False)) == atoms.diagnostics
    assert not atoms.coordinates.flags.writeable and not atoms.capacities.flags.writeable


def test_later_fps_tie_coordinate_priority_and_original_row_duplicate_tie() -> None:
    points = _corners()
    atoms = build_spatial_atoms(points, csr_matrix(np.ones((4, 1), dtype=np.int64)), 3)
    np.testing.assert_array_equal(atoms.anchor_rows, [3, 0, 1])
    np.testing.assert_array_equal(atoms.cluster_ids, [1, 2, 0, 0])
    duplicate = np.vstack((points, points[3]))
    with_duplicate = build_spatial_atoms(duplicate, csr_matrix(np.ones((5, 1), dtype=np.int64)), 4)
    np.testing.assert_array_equal(with_duplicate.anchor_rows, [3, 0, 1, 2])
    assert with_duplicate.cluster_ids[3] == with_duplicate.cluster_ids[4] == 0
    np.testing.assert_array_equal(with_duplicate.capacities, [0.4, 0.2, 0.2, 0.2])


def test_anchors_ignore_rna_and_zero_rna_cells_are_retained() -> None:
    points = _corners()
    first = build_spatial_atoms(points, csr_matrix(np.ones((4, 2), dtype=np.int64)), 2)
    counts = csr_matrix(np.array([[9, 7], [0, 0], [1, 0], [0, 1]], dtype=np.int64))
    second = build_spatial_atoms(points, counts, 2)
    np.testing.assert_array_equal(first.anchor_rows, second.anchor_rows)
    np.testing.assert_array_equal(first.cluster_ids, second.cluster_ids)
    np.testing.assert_array_equal(first.coordinates, second.coordinates)
    np.testing.assert_array_equal(first.capacities, second.capacities)
    assert second.diagnostics["cells"] == 4 and second.diagnostics["zero_rna_cells"] == 1
    assert second.diagnostics["cluster_cell_counts"] == [3, 1]
    assert second.diagnostics["cluster_zero_rna_cells"] == [1, 0]
    assert second.diagnostics["total_rna_before"] == second.diagnostics["total_rna_after"] == 18


def test_hand_rna_weighted_cell_to_atom_hellinger_dispersion() -> None:
    points = np.array([[0.0, 0.0], [0.1, 0.0], [2.0, 0.0]])
    counts = csr_matrix(np.array([[1, 0, 0], [0, 3, 0], [2, 0, 0]], dtype=np.int64))
    atoms = build_spatial_atoms(points, counts, 2)
    np.testing.assert_array_equal(atoms.anchor_rows, [1, 2])
    np.testing.assert_array_equal(atoms.cluster_ids, [0, 0, 1])
    expected = (7 - 3 * math.sqrt(3)) / 8
    np.testing.assert_allclose(
        atoms.diagnostics["cluster_rna_weighted_hellinger_dispersion"], [expected, 0], atol=2e-15
    )
    assert atoms.diagnostics["rna_weighted_mean_hellinger_dispersion"] == pytest.approx(
        expected * 4 / 6
    )
    assert atoms.diagnostics["atom_uniform_mean_hellinger_dispersion"] == pytest.approx(
        expected / 2
    )
    np.testing.assert_array_equal(atoms.counts.toarray()[:, -1], [0, 0])


def test_empirical_quantization_witness_bounds_and_chunked_dispersion() -> None:
    # More than the core's 1024-cell chunk, with known two-coordinate clusters.
    points = np.repeat(np.array([[0.0, 0.0], [2.0, 0.0]]), [600, 500], axis=0)
    counts = np.tile(np.array([[1, 3, 0]], dtype=np.int64), (1100, 1))
    atoms = build_spatial_atoms(points, csr_matrix(counts), 2)
    assert atoms.diagnostics["cluster_mean_max_error"] == 0
    assert atoms.diagnostics["cluster_mean_rms_error"] == 0
    np.testing.assert_array_equal(atoms.capacities, [600 / 1100, 500 / 1100])
    np.testing.assert_allclose(
        atoms.diagnostics["cluster_rna_weighted_hellinger_dispersion"], [0, 0], atol=2e-15
    )
    for i in range(2):
        members = points[atoms.cluster_ids == i]
        np.testing.assert_array_equal(atoms.coordinates[i], members.mean(axis=0))


def _slice(coordinates: np.ndarray, counts: np.ndarray) -> AtomSlice:
    n = len(coordinates)
    return AtomSlice(
        coordinates,
        csr_matrix(counts, dtype=np.int64),
        np.ones(n) / n,
        np.arange(n, dtype=np.int64),
        np.arange(n, dtype=np.int64),
    )


def test_hand_all_gene_hellinger_and_own_median_distance_normalization() -> None:
    source = _slice(
        np.array([[0.0, 0], [3.0, 4], [6.0, 8]]), np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0]])
    )
    target = _slice(np.array([[10.0, -4], [16.0, 4]]), np.array([[1, 3, 0], [1, 0, 0]]))
    expression, dx, dy, diagnostics = atom_costs(source, target)
    expected = np.array(
        [
            [0.5, 0],
            [1 - math.sqrt(0.125) - math.sqrt(0.375), 1 - math.sqrt(0.5)],
            [1 - math.sqrt(0.75), 1],
        ]
    )
    np.testing.assert_allclose(expression, expected, rtol=0, atol=2e-15)
    np.testing.assert_array_equal(dx, [[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    np.testing.assert_array_equal(dy, [[0, 1], [1, 0]])
    assert diagnostics["source_positive_pair_distance_median"] == 5
    assert diagnostics["target_positive_pair_distance_median"] == 10
    scaled = _slice(source.coordinates * 7 + np.array([11.0, -5]), source.counts.toarray())
    scaled_expression, scaled_dx, _, _ = atom_costs(scaled, target)
    np.testing.assert_array_equal(scaled_expression, expression)
    np.testing.assert_allclose(scaled_dx, dx, rtol=0, atol=2e-15)
    assert json.loads(json.dumps(diagnostics, allow_nan=False)) == diagnostics


def test_zero_rna_atom_and_insufficient_distinct_coordinates_fail_without_adaptation() -> None:
    points = np.array([[0.0, 0], [1.0, 0]])
    with pytest.raises(ValueError, match="zero RNA"):
        build_spatial_atoms(points, csr_matrix([[0, 0], [1, 2]], dtype=np.int64), 2)
    with pytest.raises(ValueError, match="distinct"):
        build_spatial_atoms(np.zeros((3, 2)), csr_matrix(np.ones((3, 1), dtype=np.int64)), 2)
    for atoms in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            build_spatial_atoms(
                points, csr_matrix([[1], [1]], dtype=np.int64), atoms  # type: ignore[arg-type]
            )


def test_invalid_counts_coordinates_and_cost_preconditions_are_rejected() -> None:
    points = np.array([[0.0, 0], [1.0, 0]])
    for counts in (
        csr_matrix([[0.1], [1.0]]),
        csr_matrix([[-1], [1]], dtype=np.int64),
        csr_matrix([[np.iinfo(np.int64).max, 1], [0, 0]], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            build_spatial_atoms(points, counts, 2)
    with pytest.raises(ValueError, match="finite"):
        build_spatial_atoms(
            np.array([[0.0, np.nan], [1.0, 0]]), csr_matrix([[1], [1]], dtype=np.int64), 2
        )
    single = build_spatial_atoms(points, csr_matrix([[1], [1]], dtype=np.int64), 1)
    with pytest.raises(ValueError, match="positive pair"):
        atom_costs(single, single)
    a = _slice(points, np.ones((2, 2), dtype=np.int64))
    b = _slice(points, np.ones((2, 3), dtype=np.int64))
    with pytest.raises(ValueError, match="same gene"):
        atom_costs(a, b)


def test_atomslice_rejects_uniform_weights_for_unequal_cluster_sizes() -> None:
    points = np.array([[0.0, 0], [1.0, 0]])
    with pytest.raises(ValueError, match="cell fraction"):
        AtomSlice(
            points,
            csr_matrix([[1], [1]], dtype=np.int64),
            np.array([0.5, 0.5]),
            np.array([0, 0, 1], dtype=np.int64),
            np.array([0, 2], dtype=np.int64),
        )
