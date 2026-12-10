"""Aggregate raw molecular observations and score already fixed spatial maps.

No files, row IDs, annotations, feature selection or optimization are exposed.
Spatial axes use stored units; channels are never smoothed into one another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, map_coordinates  # type: ignore[import-untyped]
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

Array: TypeAlias = NDArray[np.float64]
Diagnostics: TypeAlias = dict[str, int | float | str | list[int]]
_BLOCK_SIZE = 32


def _axis(values: Array, name: str) -> Array:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must be a finite increasing axis with at least two points.")
    tolerance = float(64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(axis)))))
    if not np.allclose(axis, np.linspace(axis[0], axis[-1], len(axis)), rtol=0, atol=tolerance):
        raise ValueError(f"{name} must be a uniformly spaced center axis.")
    return axis


@dataclass(frozen=True)
class MolecularFields:
    """Nonnegative transformed fields on a stored-coordinate (x,y) raster.

    x/y have shapes (W,)/(H,). cell_density and total_rna have shape (1,H,W),
    genes has shape (G,H,W) in original supplied gene order. Each array is copied
    read-only. Values are log1p(raw bin totals), then Gaussian-smoothed spatially;
    no cell-library, gene-library or cross-channel normalization is implied.
    diagnostics records exact integer totals before/after sparse aggregation.
    """

    x: Array
    y: Array
    cell_density: Array
    total_rna: Array
    genes: Array
    diagnostics: Diagnostics = field(default_factory=dict)

    def __post_init__(self) -> None:
        x, y = _axis(self.x, "x"), _axis(self.y, "y")
        for name, values in (("x", x), ("y", y)):
            copied = values.copy()
            copied.flags.writeable = False
            object.__setattr__(self, name, copied)
        for name in ("cell_density", "total_rna", "genes"):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if (
                values.ndim != 3
                or values.shape[1:] != (len(y), len(x))
                or values.shape[0] < 1
                or (name != "genes" and values.shape[0] != 1)
                or not np.isfinite(values).all()
                or np.any(values < 0)
            ):
                raise ValueError("Fields must be finite nonnegative channels-by-y-by-x arrays.")
            copied = values.copy()
            copied.flags.writeable = False
            object.__setattr__(self, name, copied)
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))


@dataclass(frozen=True)
class FieldScores:
    """Bidirectional cosine losses, retaining every original gene channel equally.

    Scalar controls are separate from gene_losses (G,); an empty input or warped
    channel contributes cosine zero and hence loss one when empty both ways.
    """

    cell_density_loss: float
    total_rna_loss: float
    gene_losses: Array


def aggregate_fields(
    coords: Array,
    gene_counts: csr_matrix,
    x: Array,
    y: Array,
    sigma: float = 1.0,
) -> MolecularFields:
    """Bin raw cell counts without dropping coordinates or normalizing libraries.

    coords is finite (n,2), in the same stored units as uniform increasing x/y
    center axes. All coordinates must lie in their closed center rectangle.
    Nearest-bin indices are floor((coordinate-start)/step+0.5), without clipping.
    gene_counts must be a nonnegative int64 CSR (n,G), n,G>=1, with total fitting
    int64. A sparse pixel-by-cell incidence matrix multiplies the sparse counts;
    no dense cell-by-gene matrix is created. Exact per-gene conservation is
    checked before float conversion. Raw bin counts, cell totals and RNA totals
    separately undergo log1p then Gaussian sigma in reduced-grid pixels, reflect
    boundaries and truncate=4. The gene/channel axis has sigma zero.
    """
    xa, ya = _axis(x, "x"), _axis(y, "y")
    points = np.asarray(coords, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or len(points) < 1
        or not np.isfinite(points).all()
        or not isinstance(gene_counts, csr_matrix)
        or gene_counts.dtype != np.int64
        or gene_counts.shape[0] != len(points)
        or gene_counts.shape[1] < 1
        or np.any(gene_counts.data < 0)
        or not np.isfinite(sigma)
        or sigma < 0
    ):
        raise ValueError("Require finite (n,2) coordinates, nonnegative int64 CSR and sigma>=0.")
    if np.any(points < [xa[0], ya[0]]) or np.any(points > [xa[-1], ya[-1]]):
        raise ValueError("Every coordinate must lie within the closed center rectangle.")
    total = sum(int(value) for value in gene_counts.data)
    if total > np.iinfo(np.int64).max:
        raise ValueError("Combined raw gene counts must fit int64 before aggregation.")
    steps = np.array([(xa[-1] - xa[0]) / (len(xa) - 1), (ya[-1] - ya[0]) / (len(ya) - 1)])
    indices = np.floor((points - [xa[0], ya[0]]) / steps + 0.5).astype(np.int64)
    pixels = indices[:, 1] * len(xa) + indices[:, 0]
    shape = len(ya), len(xa)
    incidence = csr_matrix(
        (np.ones(len(points), dtype=np.int64), (pixels, np.arange(len(points)))),
        shape=(len(xa) * len(ya), len(points)),
        dtype=np.int64,
    )
    binned = incidence @ gene_counts
    before = np.asarray(gene_counts.sum(axis=0), dtype=np.int64).ravel()
    after = np.asarray(binned.sum(axis=0), dtype=np.int64).ravel()
    if not np.array_equal(before, after):
        raise ValueError("Sparse aggregation failed exact per-gene count conservation.")
    cell_bins = np.bincount(pixels, minlength=len(xa) * len(ya)).reshape((1, *shape))
    rna_bins = np.asarray(binned.sum(axis=1), dtype=np.int64).reshape((1, *shape))
    gene_bins = binned.toarray().T.reshape((gene_counts.shape[1], *shape))

    def transform(raw: NDArray[np.int64]) -> Array:
        return np.asarray(
            gaussian_filter(np.log1p(raw), sigma=(0.0, sigma, sigma), mode="reflect", truncate=4.0),
            dtype=np.float64,
        )

    return MolecularFields(
        xa,
        ya,
        transform(cell_bins),
        transform(rna_bins),
        transform(gene_bins),
        {
            "cells_before": len(points),
            "cells_after": int(cell_bins.sum()),
            "gene_totals_before": before.tolist(),
            "gene_totals_after": after.tolist(),
            "total_rna_before": total,
            "total_rna_after": int(rna_bins.sum()),
            "count_conservation": "PASS",
            "sigma_reduced_pixels": float(sigma),
        },
    )


def _grid(fields: MolecularFields) -> Array:
    xx, yy = np.meshgrid(fields.x, fields.y, indexing="xy")
    return np.column_stack((xx.ravel(), yy.ravel()))


def _sample_indices(fields: MolecularFields, points: Array) -> Array:
    outside = (
        (points[:, 0] < fields.x[0])
        | (points[:, 0] > fields.x[-1])
        | (points[:, 1] < fields.y[0])
        | (points[:, 1] > fields.y[-1])
    )
    ix = np.interp(points[:, 0], fields.x, np.arange(len(fields.x), dtype=float))
    iy = np.interp(points[:, 1], fields.y, np.arange(len(fields.y), dtype=float))
    ix[outside] = -1.0
    iy[outside] = -1.0
    return np.vstack((iy, ix))


def _sample_block(images: Array, indices: Array) -> Array:
    channels, pixels = len(images), indices.shape[1]
    positions = np.empty((3, channels, pixels), dtype=np.float64)
    positions[0] = np.arange(channels)[:, None]
    positions[1:] = indices[:, None, :]
    return np.asarray(
        map_coordinates(images, positions, order=1, mode="constant", cval=0.0, prefilter=False),
        dtype=np.float64,
    )


def _cosines(images: Array, warped: Array) -> Array:
    original = images.reshape((len(images), -1))
    original_max = original.max(axis=1, keepdims=True)
    warped_max = warped.max(axis=1, keepdims=True)
    original = np.divide(
        original, original_max, out=np.zeros_like(original), where=original_max > 0
    )
    warped = np.divide(warped, warped_max, out=np.zeros_like(warped), where=warped_max > 0)
    denominator = np.linalg.norm(original, axis=1) * np.linalg.norm(warped, axis=1)
    numerator = np.einsum("ij,ij->i", original, warped)
    return np.clip(
        np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0),
        0.0,
        1.0,
    )


def _losses(source: Array, target: Array, source_indices: Array, target_indices: Array) -> Array:
    losses = np.empty(len(source), dtype=np.float64)
    for start in range(0, len(source), _BLOCK_SIZE):
        end = min(start + _BLOCK_SIZE, len(source))
        forward = _sample_block(source[start:end], source_indices)
        reverse = _sample_block(target[start:end], target_indices)
        losses[start:end] = 1.0 - 0.5 * (
            _cosines(target[start:end], forward) + _cosines(source[start:end], reverse)
        )
    return np.clip(losses, 0.0, 1.0)


def compare_fields(
    source: MolecularFields, target: MolecularFields, matrix: Array, offset: Array
) -> FieldScores:
    """Score a fixed source-to-target affine map with cached coordinate warps.

    matrix (2,2)/offset (2,) use stored units, target=A@source+b. Both directions
    use their own raster grid; bilinear samples outside the closed input frame
    are zero. Cosine denominators use actually sampled/cropped warped norms.
    A zero original or warped channel has cosine zero. All G channels, including
    empty ones, remain in supplied order, with no gene weighting or selection.
    Sampling runs in at most 32-channel blocks. No maps are fitted or selected.
    Nonfinite or singular maps and unequal gene counts raise ValueError.
    """
    a, b = np.asarray(matrix, dtype=np.float64), np.asarray(offset, dtype=np.float64)
    if (
        a.shape != (2, 2)
        or b.shape != (2,)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or len(source.genes) != len(target.genes)
    ):
        raise ValueError("Require a finite 2x2 map, length-two offset and equal gene channels.")
    try:
        inverse = np.linalg.inv(a)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The fixed source-to-target map must be invertible.") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        source_points = (_grid(target) - b) @ inverse.T
        target_points = _grid(source) @ a.T + b
    if not np.isfinite(source_points).all() or not np.isfinite(target_points).all():
        raise ValueError("Mapped coordinates are nonfinite.")
    source_indices = _sample_indices(source, source_points)
    target_indices = _sample_indices(target, target_points)
    return FieldScores(
        float(_losses(source.cell_density, target.cell_density, source_indices, target_indices)[0]),
        float(_losses(source.total_rna, target.total_rna, source_indices, target_indices)[0]),
        _losses(source.genes, target.genes, source_indices, target_indices),
    )
