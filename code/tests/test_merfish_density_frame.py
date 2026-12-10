"""Small independent Gaussian/mass fixtures; no real images or reference points."""

import numpy as np
import pytest

from verify_merfish_density_frame import expected_axes, reconstruct_density


def test_expanded_axes_hand_example() -> None:
    x, y = expected_axes(np.array([[2.0, 4.0], [6.0, 10.0]]), 1.0, 1.5)
    np.testing.assert_array_equal(x, np.arange(1.0, 7.0))
    np.testing.assert_array_equal(y, np.arange(2.5, 11.5))


def test_one_cell_kernel_mass_symmetry_and_adjacent_ratio() -> None:
    axis = np.arange(-10.0, 11.0)
    field = reconstruct_density(np.array([[0.0, 0.0]]), axis, axis, 1.0, 1.0)
    assert abs(field.sum() - 1) < 1e-14
    np.testing.assert_allclose(field, field[::-1, ::-1], atol=1e-15)
    assert np.isclose(field[10, 11] / field[10, 10], np.exp(-1 / 8), rtol=1e-14)
    assert np.count_nonzero(field) == 81


def test_multiple_cells_add_and_boundary_does_not_silently_clip() -> None:
    axis = np.arange(-10.0, 11.0)
    field = reconstruct_density(np.array([[0.0, 0.0], [1.0, 0.0]]), axis, axis, 1.0, 1.0)
    assert abs(field.sum() - 2) < 1e-14
    with pytest.raises(ValueError):
        reconstruct_density(np.array([[10.0, 0.0]]), axis, axis, 1.0, 1.0)
