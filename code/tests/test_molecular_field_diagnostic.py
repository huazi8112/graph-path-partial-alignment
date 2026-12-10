"""Invented small count/coordinate fixtures only; no external files or references."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter  # type: ignore[import-untyped]
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.density_registration import DensityRaster, symmetric_cosine_loss
from paper2_alignment.molecular_field_diagnostic import (
    MolecularFields,
    aggregate_fields,
    compare_fields,
)


def _fixture(sigma: float = 0) -> MolecularFields:
    points = np.array([[0.0, 0.0], [0.5, 0.0], [0.49, 0.0], [2.0, 1.0]])
    counts = csr_matrix(np.array([[1, 0, 0], [2, 3, 0], [4, 0, 0], [0, 5, 0]], dtype=np.int64))
    return aggregate_fields(points, counts, np.arange(3.0), np.arange(2.0), sigma)


def test_nearest_half_up_raw_totals_and_exact_conservation() -> None:
    fields = _fixture()
    expected = np.array([[[5, 2, 0], [0, 0, 0]], [[0, 3, 0], [0, 0, 5]], np.zeros((2, 3))])
    np.testing.assert_allclose(fields.genes, np.log1p(expected))
    np.testing.assert_allclose(fields.cell_density[0], np.log1p([[2, 1, 0], [0, 0, 1]]))
    np.testing.assert_allclose(fields.total_rna[0], np.log1p([[5, 5, 0], [0, 0, 5]]))
    assert fields.diagnostics["gene_totals_before"] == [7, 8, 0]
    assert fields.diagnostics["gene_totals_after"] == [7, 8, 0]
    assert fields.diagnostics["total_rna_before"] == fields.diagnostics["total_rna_after"] == 15
    assert fields.diagnostics["cells_before"] == fields.diagnostics["cells_after"] == 4
    assert not fields.genes.flags.writeable


def test_sigma_is_after_log_spatial_only_reflect_truncate_four() -> None:
    raw = _fixture()
    smoothed = _fixture(1)
    expected = gaussian_filter(raw.genes, sigma=(0, 1, 1), mode="reflect", truncate=4)
    np.testing.assert_allclose(smoothed.genes, expected)
    assert np.count_nonzero(smoothed.genes[2]) == 0
    assert smoothed.diagnostics["sigma_reduced_pixels"] == 1


def test_identity_nonempty_channels_zero_loss_empty_gene_retained_loss_one() -> None:
    fields = _fixture()
    result = compare_fields(fields, fields, np.eye(2), np.zeros(2))
    assert result.cell_density_loss == pytest.approx(0, abs=2e-15)
    assert result.total_rna_loss == pytest.approx(0, abs=2e-15)
    np.testing.assert_allclose(result.gene_losses, [0, 0, 1], atol=2e-15)
    assert len(result.gene_losses) == 3


def test_translation_scale_xy_and_inverse_swap_match_legacy_scalar_definition() -> None:
    source = _fixture(1)
    target = MolecularFields(
        2 * source.x + 7,
        4 * source.y - 4,
        source.cell_density,
        source.total_rna,
        source.genes,
    )
    matrix, offset = np.diag([2.0, 4.0]), np.array([7.0, -4.0])
    result = compare_fields(source, target, matrix, offset)
    reverse = compare_fields(
        target, source, np.linalg.inv(matrix), -np.linalg.solve(matrix, offset)
    )
    np.testing.assert_allclose(result.gene_losses, reverse.gene_losses, atol=2e-15)
    assert result.cell_density_loss == pytest.approx(reverse.cell_density_loss, abs=2e-15)
    expected = symmetric_cosine_loss(
        matrix,
        offset,
        DensityRaster(source.x, source.y, source.total_rna[0]),
        DensityRaster(target.x, target.y, target.total_rna[0]),
    )
    assert result.total_rna_loss == pytest.approx(expected, abs=2e-15)
    assert result.total_rna_loss == pytest.approx(0, abs=2e-15)
    wrong = compare_fields(source, target, matrix, offset[::-1])
    assert wrong.total_rna_loss == 1
    # An oblique map has no exactly boundary-aligned samples in this fixture.
    oblique, shift = np.array([[1.0, 0.1], [0.05, 0.9]]), np.array([0.23, 0.17])
    other = _fixture(0)
    forward = compare_fields(source, other, oblique, shift)
    backward = compare_fields(
        other, source, np.linalg.inv(oblique), -np.linalg.solve(oblique, shift)
    )
    np.testing.assert_allclose(forward.gene_losses, backward.gene_losses, atol=2e-15)


def test_block_boundary_different_frames_and_clipped_warp_norms() -> None:
    x, y = np.arange(4.0), np.arange(3.0)
    base = np.arange(1, 13, dtype=float).reshape((1, 3, 4))
    genes = np.repeat(base, 35, axis=0)
    genes[33] = 0
    source = MolecularFields(x, y, base, base, genes)
    target = MolecularFields(x + 1, y, base, base, genes)
    result = compare_fields(source, target, np.eye(2), np.zeros(2))
    for i in range(35):
        if i == 33:
            assert result.gene_losses[i] == 1
        else:
            expected = symmetric_cosine_loss(
                np.eye(2),
                np.zeros(2),
                DensityRaster(x, y, genes[i]),
                DensityRaster(x + 1, y, genes[i]),
            )
            assert result.gene_losses[i] == pytest.approx(expected, abs=2e-15)


@pytest.mark.parametrize("bad", [np.array([[0.0, np.nan]]), np.array([[-0.01, 0]]), np.zeros(2)])
def test_invalid_or_outside_coordinates_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        aggregate_fields(bad, csr_matrix([[1]], dtype=np.int64), np.arange(2.0), np.arange(2.0))


def test_invalid_count_dtype_negative_overflow_grid_and_sigma_rejected() -> None:
    point = np.array([[0.0, 0.0]])
    axes = np.arange(2.0)
    for counts in [csr_matrix([[0.5]]), csr_matrix([[-1]], dtype=np.int64), np.array([[1]])]:
        with pytest.raises(ValueError):
            aggregate_fields(point, counts, axes, axes)
    with pytest.raises(ValueError, match="fit int64"):
        aggregate_fields(point, csr_matrix([[np.iinfo(np.int64).max, 1]]), axes, axes)
    for grid in [np.array([0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0, 3.0])]:
        with pytest.raises(ValueError):
            aggregate_fields(point, csr_matrix([[1]], dtype=np.int64), grid, axes)
    for sigma in [-1.0, np.nan]:
        with pytest.raises(ValueError):
            aggregate_fields(point, csr_matrix([[1]], dtype=np.int64), axes, axes, sigma)


def test_invalid_maps_unequal_channels_and_empty_original_channel() -> None:
    fields = _fixture()
    for matrix, offset in [(np.zeros((2, 2)), np.zeros(2)), (np.eye(2), np.array([np.nan, 0]))]:
        with pytest.raises(ValueError):
            compare_fields(fields, fields, matrix, offset)
    other = MolecularFields(
        fields.x, fields.y, fields.cell_density, fields.total_rna, fields.genes[:1]
    )
    with pytest.raises(ValueError, match="equal gene"):
        compare_fields(fields, other, np.eye(2), np.zeros(2))
    empty = MolecularFields(
        fields.x,
        fields.y,
        np.zeros_like(fields.cell_density),
        np.zeros_like(fields.total_rna),
        np.zeros_like(fields.genes),
    )
    result = compare_fields(empty, fields, np.eye(2), np.zeros(2))
    assert result.cell_density_loss == result.total_rna_loss == 1
    np.testing.assert_array_equal(result.gene_losses, np.ones(3))
