"""One fixed computational bridge from admitted centroids to archived density frames.

This independently implements the public rasterizer's Gaussian formula. It
does not import/execute downloaded code, fit a transform or read annotations.
Provider blur is in the original convention: sigma = 2*blur*dx, radius=ceil(4*blur).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def expected_axes(
    coordinates: NDArray[np.float64], dx: float, expand: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return provider-style expanded native axes without shifting cell coordinates."""
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not np.isfinite(coordinates).all():
        raise ValueError("Require finite (cells,2) original coordinates.")
    if len(coordinates) < 2 or not np.isfinite(dx) or dx <= 0 or expand < 1:
        raise ValueError("Require multiple cells, positive dx, expansion>=1.")
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    if np.any(high <= low):
        raise ValueError("Native frame generation requires nonzero extent on both axes.")
    center = (low + high) / 2
    halfwidth = (high - low) * expand / 2
    return (
        np.arange(center[0] - halfwidth[0], center[0] + halfwidth[0], dx),
        np.arange(center[1] - halfwidth[1], center[1] + halfwidth[1], dx),
    )


def reconstruct_density(
    coordinates: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    dx: float,
    blur: float,
) -> NDArray[np.float64]:
    """Sum fixed unit-mass, finite-window Gaussian cell kernels in native y/x order.

    This narrowly scoped bridge requires complete windows inside the padded
    frame. A boundary mismatch raises rather than clipping or changing a kernel.
    Coordinates and dx remain in unverified provider units. Cell order is retained.
    """
    if dx <= 0 or blur <= 0 or not np.isfinite(coordinates).all():
        raise ValueError("Require positive dx/blur and finite original centroids.")
    radius = int(np.ceil(4 * blur))
    cx = np.rint((coordinates[:, 0] - x[0]) / dx).astype(np.int64)
    cy = np.rint((coordinates[:, 1] - y[0]) / dx).astype(np.int64)
    if (
        np.any(cx - radius < 0)
        or np.any(cx + radius >= len(x))
        or np.any(cy - radius < 0)
        or np.any(cy + radius >= len(y))
    ):
        raise ValueError("A reconstruction window is outside the fixed padded frame; stop bridge.")
    result = np.zeros((len(y), len(x)), dtype=float)
    offsets = np.arange(-radius, radius + 1)
    denominator = 2 * (2 * blur * dx) ** 2
    for begin in range(0, len(coordinates), 1024):
        stop = min(begin + 1024, len(coordinates))
        cols = cx[begin:stop, None] + offsets[None, :]
        rows = cy[begin:stop, None] + offsets[None, :]
        kx = np.exp(-((x[cols] - coordinates[begin:stop, 0, None]) ** 2) / denominator)
        ky = np.exp(-((y[rows] - coordinates[begin:stop, 1, None]) ** 2) / denominator)
        kx /= kx.sum(axis=1, keepdims=True)
        ky /= ky.sum(axis=1, keepdims=True)
        weights = ky[:, :, None] * kx[:, None, :]
        rr = np.broadcast_to(rows[:, :, None], weights.shape)
        cc = np.broadcast_to(cols[:, None, :], weights.shape)
        np.add.at(result, (rr.ravel(), cc.ravel()), weights.ravel())
    return result


def bridge_metrics(
    coordinates: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    image: NDArray[np.float64],
    *,
    dx: float,
    expand: float,
    blur: float,
    axis_atol: float,
    pixel_atol: float,
    relative_atol: float,
) -> tuple[dict[str, float | bool | str], NDArray[np.float64]]:
    """Compare fixed axes/full pixels once; numerical agreement is not anatomy truth."""
    px, py = expected_axes(coordinates, dx, expand)
    if len(px) != len(x) or len(py) != len(y) or image.shape != (len(y), len(x)):
        raise ValueError("Native axis/image shapes disagree with the prespecified centroid raster.")
    axis_error = max(float(np.max(np.abs(px - x))), float(np.max(np.abs(py - y))))
    rebuilt = reconstruct_density(coordinates, x, y, dx, blur)
    absolute_error = float(np.max(np.abs(rebuilt - image)))
    norm = float(np.linalg.norm(image))
    if norm <= 0:
        raise ValueError("The archived density norm must be positive.")
    relative_error = float(np.linalg.norm(rebuilt - image) / norm)
    return {
        "status": (
            "PASS"
            if axis_error <= axis_atol
            and absolute_error <= pixel_atol
            and relative_error <= relative_atol
            else "FAIL"
        ),
        "axis_max_abs_error": axis_error,
        "pixel_max_abs_error": absolute_error,
        "pixel_relative_l2_error": relative_error,
        "reconstructed_total_cell_weight": float(rebuilt.sum()),
        "archived_total_cell_weight": float(image.sum()),
        "cells": float(len(coordinates)),
        "spatial_transform_fitted": False,
        "physical_unit_verified": False,
    }, rebuilt
