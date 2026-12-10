"""Tiny independent coordinate/image fixtures; no landmarks or research data."""

import numpy as np
import pytest

from paper2_alignment.density_registration import (
    DensityRaster,
    moments,
    prepare_density,
    symmetric_cosine_loss,
    transformation,
)


def _gaussian(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return np.exp(-((xx - 0.25) ** 2 + 2 * (yy + 0.5) ** 2))


def test_identity_and_copied_arrays() -> None:
    x, y = np.linspace(-2, 2, 17), np.linspace(-2, 2, 13)
    image = _gaussian(x, y)
    raster = DensityRaster(x, y, image)
    image[:] = 0
    assert raster.image.max() > 0
    assert not raster.image.flags.writeable
    assert symmetric_cosine_loss(np.eye(2), np.zeros(2), raster, raster) == pytest.approx(
        0, abs=2e-15
    )


def test_translation_scale_and_xy_orientation() -> None:
    x, y = np.linspace(-1, 1, 9), np.linspace(-1, 1, 9)
    source = DensityRaster(x, y, _gaussian(x, y))
    target = DensityRaster(2 * x + 3, 2 * y - 2, source.image)
    correct = symmetric_cosine_loss(2 * np.eye(2), np.array([3.0, -2.0]), source, target)
    wrong = symmetric_cosine_loss(2 * np.eye(2), np.array([-2.0, 3.0]), source, target)
    assert correct == pytest.approx(0, abs=2e-15)
    assert wrong > 0.5


def test_rotation_and_reflection_without_swapped_image_axes() -> None:
    axis = np.linspace(-1, 1, 9)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    source = DensityRaster(axis, axis, _gaussian(axis, axis))
    rotated = DensityRaster(axis, axis, np.exp(-((yy - 0.25) ** 2 + 2 * (-xx + 0.5) ** 2)))
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert symmetric_cosine_loss(rotation, np.zeros(2), source, rotated) == pytest.approx(
        0, abs=2e-15
    )
    reflected = DensityRaster(axis, axis, source.image[:, ::-1])
    assert symmetric_cosine_loss(
        np.diag([-1.0, 1.0]), np.zeros(2), source, reflected
    ) == pytest.approx(0, abs=2e-15)


def test_transform_formula_center_translation_and_determinant() -> None:
    cs, ct = np.array([2.0, 3.0]), np.array([-1.0, 4.0])
    p = np.array([0.0, np.log(2.0), 0.1, -0.2, np.log(3.0), 0.5])
    a, b = transformation(p, -1, cs, ct, 10.0, "affine")
    np.testing.assert_allclose(a, [[-6.0, 1.0], [0.0, 2.0 / 3]])
    np.testing.assert_allclose(a @ cs + b, ct + [1.0, -2.0])
    assert np.linalg.det(a) == pytest.approx(-4)
    a, b = transformation(np.zeros(4), 1, cs, ct, 10.0, "similarity")
    np.testing.assert_array_equal(a, np.eye(2))
    np.testing.assert_array_equal(b, ct - cs)


def test_prepare_log_and_conservative_negative_roundoff() -> None:
    x, y = np.arange(3.0), np.arange(2.0)
    image = np.array([[-8 * np.finfo(float).eps, 1.0, 3.0], [7.0, 15.0, 31.0]])
    raster = prepare_density(x, y, image, smoothing_sigma=0)
    np.testing.assert_allclose(raster.image, [[0, np.log(2), np.log(4)], np.log([8, 16, 32])])
    bad = image.copy()
    bad[0, 0] = -1e-5
    with pytest.raises(ValueError, match="Negative density"):
        prepare_density(x, y, bad)


def test_preparation_rounding_frame_and_minimum_two() -> None:
    x, y = np.linspace(10, 30, 20), np.linspace(-8, 4, 5)
    raster = prepare_density(x, y, np.ones((5, 20)), max_edge=10)
    assert raster.image.shape == (2, 10)  # 2.5 rounds to even, rather than to 3.
    np.testing.assert_array_equal(raster.x[[0, -1]], [10, 30])
    np.testing.assert_array_equal(raster.y[[0, -1]], [-8, 4])
    np.testing.assert_allclose(raster.image, np.log(2))
    thin = prepare_density(np.arange(100.0), np.arange(2.0), np.ones((2, 100)), max_edge=10)
    assert thin.image.shape == (2, 10)


def test_image_weighted_physical_moments() -> None:
    raster = DensityRaster(np.array([-1.0, 1.0]), np.array([-2.0, 2.0]), np.ones((2, 2)))
    center, covariance = moments(raster)
    np.testing.assert_allclose(center, [0, 0], atol=0)
    np.testing.assert_allclose(covariance, [[1, 0], [0, 4]], atol=0)
    with pytest.raises(ValueError, match="positive total"):
        moments(DensityRaster(raster.x, raster.y, np.zeros((2, 2))))


def test_nonuniform_axes_have_correct_bilinear_coordinate_interpolation() -> None:
    x, y = np.array([0.0, 1.0, 3.0]), np.array([-2.0, 0.0, 1.0])
    xx, yy = np.meshgrid(x, y, indexing="xy")
    raster = prepare_density(x, y, np.expm1(5 + xx + 2 * yy), smoothing_sigma=0)
    gridx, gridy = np.meshgrid(raster.x, raster.y, indexing="xy")
    np.testing.assert_allclose(raster.image, 5 + gridx + 2 * gridy)


def test_zero_outside_and_zero_input_norm_policy() -> None:
    axis = np.linspace(-1, 1, 5)
    source = DensityRaster(axis, axis, np.ones((5, 5)))
    target = DensityRaster(axis + 100, axis + 100, np.ones((5, 5)))
    assert symmetric_cosine_loss(np.eye(2), np.zeros(2), source, target) == 1
    empty = DensityRaster(axis, axis, np.zeros((5, 5)))
    with pytest.raises(ValueError, match="positive input"):
        symmetric_cosine_loss(np.eye(2), np.zeros(2), source, empty)
    with pytest.raises(ValueError, match="invertible"):
        symmetric_cosine_loss(np.zeros((2, 2)), np.zeros(2), source, target)


@pytest.mark.parametrize(
    "x,y,image",
    [
        (np.array([1.0, 0.0]), np.arange(2.0), np.ones((2, 2))),
        (np.arange(2.0), np.arange(2.0), np.ones((3, 2))),
        (np.array([0.0, np.nan]), np.arange(2.0), np.ones((2, 2))),
        (np.arange(2.0), np.arange(2.0), np.array([[1.0, 0], [0, np.nan]])),
    ],
)
def test_invalid_rasters_raise(x: np.ndarray, y: np.ndarray, image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        prepare_density(x, y, image)


def test_invalid_transform_and_preprocessing_parameters() -> None:
    with pytest.raises(ValueError):
        transformation(np.zeros(6), 1, np.zeros(2), np.zeros(2), 1, "similarity")
    with pytest.raises(ValueError):
        transformation(np.zeros(4), 0, np.zeros(2), np.zeros(2), 1, "similarity")
    with pytest.raises(ValueError):
        transformation(np.array([0.0, -1000, 0, 0]), 1, np.zeros(2), np.zeros(2), 1, "similarity")
    with pytest.raises(ValueError):
        prepare_density(np.arange(2.0), np.arange(2.0), np.ones((2, 2)), max_edge=1)
