"""Standard image-only coordinate transforms and symmetric density similarity.

This module has no optimizer, file access, landmark input or learned intensity
correction. Stored coordinates are (x, y); image arrays are indexed (y, x).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, map_coordinates  # type: ignore[import-untyped]

Array: TypeAlias = NDArray[np.float64]
Model: TypeAlias = Literal["similarity", "affine"]


def _axis(values: Array, name: str) -> Array:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must be a finite increasing axis with at least two points.")
    return axis


@dataclass(frozen=True)
class DensityRaster:
    """An immutable nonnegative raster with increasing stored-coordinate axes.

    x, y have shapes (width,), (height,), in the provider's stored spatial units.
    image has shape (height, width). No conversion to physical micrometers is
    implied. A zero image can be represented, but moments and registration loss
    require positive image norm. Construction copies arrays and makes them
    read-only; it performs no logarithm, smoothing or normalization.
    """

    x: Array
    y: Array
    image: Array

    def __post_init__(self) -> None:
        x, y = _axis(self.x, "x"), _axis(self.y, "y")
        image = np.asarray(self.image, dtype=np.float64)
        if image.shape != (len(y), len(x)) or not np.isfinite(image).all() or np.any(image < 0):
            raise ValueError("image must be finite, nonnegative and have shape (len(y),len(x)).")
        for name, values in (("x", x), ("y", y), ("image", image)):
            copied = values.copy()
            copied.flags.writeable = False
            object.__setattr__(self, name, copied)


def _sample(raster: DensityRaster, points: Array) -> Array:
    """Sample (N,2) physical (x,y) points using zero-filled bilinear interpolation."""
    outside = (
        (points[:, 0] < raster.x[0])
        | (points[:, 0] > raster.x[-1])
        | (points[:, 1] < raster.y[0])
        | (points[:, 1] > raster.y[-1])
    )
    # Interpolating physical coordinates to fractional indices also supports
    # increasing nonuniform input axes. No outside coordinate is clipped inward.
    ix = np.interp(points[:, 0], raster.x, np.arange(len(raster.x), dtype=float))
    iy = np.interp(points[:, 1], raster.y, np.arange(len(raster.y), dtype=float))
    ix[outside] = -1.0
    iy[outside] = -1.0
    return np.asarray(
        map_coordinates(
            raster.image,
            np.vstack((iy, ix)),
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ),
        dtype=np.float64,
    )


def _grid(raster: DensityRaster) -> Array:
    xx, yy = np.meshgrid(raster.x, raster.y, indexing="xy")
    return np.column_stack((xx.ravel(), yy.ravel()))


def prepare_density(
    x: Array, y: Array, image: Array, max_edge: int = 128, smoothing_sigma: float = 1.0
) -> DensityRaster:
    """Log/smooth a density raster, then reduce its grid without altering its frame.

    The input image is (len(y),len(x)), and axes use stored provider units.
    Negative magnitudes at most 64*float64_eps*max(abs(image)) are clamped to
    zero; any larger negative value raises ValueError. Apply log1p first, then
    Gaussian smoothing with reflect boundaries and sigma in native pixel units.
    Grid lengths use nearest/ties-to-even rounding, at least two samples per
    side, and no larger maximum side than max_edge or the native maximum.
    The pixel-count aspect ratio is preserved up to rounding/minimum-two effects.
    New axes span exactly the original first/last coordinate.

    No mass, intensity offset, tissue threshold or landmark enters this operation.
    """
    xa, ya = _axis(x, "x"), _axis(y, "y")
    values = np.asarray(image, dtype=np.float64)
    if values.shape != (len(ya), len(xa)) or not np.isfinite(values).all():
        raise ValueError("image must be finite and have shape (len(y),len(x)).")
    if (
        isinstance(max_edge, (bool, np.bool_))
        or not isinstance(max_edge, (int, np.integer))
        or max_edge < 2
        or not np.isfinite(smoothing_sigma)
        or smoothing_sigma < 0
    ):
        raise ValueError("Require integer max_edge>=2 and finite smoothing_sigma>=0.")
    tolerance = 64 * np.finfo(np.float64).eps * float(np.max(np.abs(values)))
    if np.any(values < -tolerance):
        raise ValueError("Negative density exceeds the fixed roundoff tolerance.")
    cleaned = np.maximum(values, 0.0)
    smoothed = gaussian_filter(np.log1p(cleaned), sigma=smoothing_sigma, mode="reflect")
    scale = min(1.0, max_edge / max(values.shape))
    height, width = (max(2, int(np.rint(size * scale))) for size in values.shape)
    new_x, new_y = np.linspace(xa[0], xa[-1], width), np.linspace(ya[0], ya[-1], height)
    native = DensityRaster(xa, ya, smoothed)
    target = DensityRaster(new_x, new_y, np.zeros((height, width)))
    result = _sample(native, _grid(target)).reshape(height, width)
    return DensityRaster(new_x, new_y, result)


def moments(raster: DensityRaster) -> tuple[Array, Array]:
    """Return image-weighted (x,y) center and 2x2 covariance in stored units.

    Pixel values are weights on their coordinate centers, not a continuous-area
    quadrature. Covariance has squared stored-coordinate units and can be singular.
    Raises ValueError for zero total image weight or nonfinite resulting moments.
    """
    maximum = float(raster.image.max())
    if maximum <= 0:
        raise ValueError("Image moments require positive total weight.")
    weights = (raster.image / maximum).ravel()
    weights /= weights.sum()
    points = _grid(raster)
    with np.errstate(over="ignore", invalid="ignore"):
        center = np.sum(weights[:, None] * points, axis=0)
        offsets = points - center
        covariance = (offsets * weights[:, None]).T @ offsets
    if not np.isfinite(center).all() or not np.isfinite(covariance).all():
        raise ValueError("Stored coordinates overflowed image moment computation.")
    return np.asarray(center, dtype=np.float64), np.asarray(covariance, dtype=np.float64)


def transformation(
    parameters: Array,
    parity: int,
    source_center: Array,
    target_center: Array,
    diagonal: float,
    model: Model,
) -> tuple[Array, Array]:
    """Return source-to-target map t=A@s+b; no image or reference point is used.

    Similarity parameters are (theta,log_scale,dx,dy). Affine appends
    (delta,shear), with theta in radians and all other parameters dimensionless.
    A=exp(log_scale)*R(theta)*[[exp(delta),shear],[0,exp(-delta)]]
      *diag(parity,1), where similarity fixes delta=shear=0.
    b=target_center+diagonal*(dx,dy)-A@source_center.
    Centers and positive target-frame diagonal use the same stored units.
    parity must be +1 or -1. Nonfinite, wrong-size or numerically singular
    transformations raise ValueError; no parameter clipping is performed.
    """
    p = np.asarray(parameters, dtype=np.float64)
    cs, ct = np.asarray(source_center, dtype=float), np.asarray(target_center, dtype=float)
    expected = 4 if model == "similarity" else 6 if model == "affine" else 0
    if (
        expected == 0
        or p.shape != (expected,)
        or cs.shape != (2,)
        or ct.shape != (2,)
        or not np.isfinite(p).all()
        or not np.isfinite(cs).all()
        or not np.isfinite(ct).all()
        or isinstance(parity, (bool, np.bool_))
        or parity not in (-1, 1)
        or not np.isfinite(diagonal)
        or diagonal <= 0
    ):
        raise ValueError("Invalid model, parameter dimensions, parity, centers or frame diagonal.")
    theta, log_scale, dx, dy = p[:4]
    delta, shear = (p[4], p[5]) if model == "affine" else (0.0, 0.0)
    try:
        scale, stretch, inverse_stretch = exp(log_scale), exp(delta), exp(-delta)
    except OverflowError as exc:
        raise ValueError("Transform exponent overflowed; parameters are not clipped.") from exc
    if min(scale, stretch, inverse_stretch) <= 0:
        raise ValueError("Transform exponent underflowed to zero.")
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    triangular = np.array([[stretch, shear], [0.0, inverse_stretch]])
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = scale * rotation @ triangular @ np.diag([parity, 1])
        offset = ct + diagonal * np.array([dx, dy]) - matrix @ cs
    if not np.isfinite(matrix).all() or not np.isfinite(offset).all():
        raise ValueError("Transform arithmetic overflowed.")
    if np.linalg.det(matrix) == 0:
        raise ValueError("Transform is numerically singular.")
    return matrix, offset


def _cosine(image: Array, warped: Array) -> float:
    maximum = float(warped.max())
    if maximum <= 0:
        return 0.0
    original = image.ravel() / float(image.max())
    moved = warped.ravel() / maximum
    similarity = float(np.dot(original, moved) / (np.linalg.norm(original) * np.linalg.norm(moved)))
    return float(np.clip(similarity, 0.0, 1.0))


def symmetric_cosine_loss(
    matrix: Array, offset: Array, source: DensityRaster, target: DensityRaster
) -> float:
    """Return 1-mean of two cosine similarities on each image's own native grid.

    matrix/offset map source (x,y) to target (x,y) in stored units. The forward
    comparison samples source at A^-1@(target_grid-b); the reverse comparison
    samples target at A@source_grid+b. Each cosine uses the actually sampled,
    cropped warped-image norm, including zero-filled outside points. Input image
    norms must be positive; an entirely zero warp contributes cosine zero.
    Singular/nonfinite maps or nonfinite mapped coordinates raise ValueError.
    No overlap threshold, Jacobian density factor or intensity offset is fitted.
    """
    a, b = np.asarray(matrix, dtype=float), np.asarray(offset, dtype=float)
    if (
        a.shape != (2, 2)
        or b.shape != (2,)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or source.image.max() <= 0
        or target.image.max() <= 0
    ):
        raise ValueError("Require a finite 2x2 map, length-two offset and positive input norms.")
    try:
        inverse = np.linalg.inv(a)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The source-to-target map must be invertible.") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        source_points = (_grid(target) - b) @ inverse.T
        target_points = _grid(source) @ a.T + b
    if not np.isfinite(source_points).all() or not np.isfinite(target_points).all():
        raise ValueError("Mapped coordinates are nonfinite.")
    forward = _sample(source, source_points).reshape(target.image.shape)
    reverse = _sample(target, target_points).reshape(source.image.shape)
    similarity = 0.5 * (_cosine(target.image, forward) + _cosine(source.image, reverse))
    return float(np.clip(1.0 - similarity, 0.0, 1.0))
