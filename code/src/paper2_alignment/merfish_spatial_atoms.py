"""Deterministic observed-cell coarsening for a bounded strong-baseline run.

All cells and supplied genes are retained. Spatial anchors use coordinates
only; RNA does not choose anchors, cluster boundaries or atom count. This
module has no file access, landmark input, registration fit or OT solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

Array: TypeAlias = NDArray[np.float64]
IndexArray: TypeAlias = NDArray[np.int64]
Diagnostics: TypeAlias = dict[str, int | float | str | list[int] | list[float]]
_ATOL = 1e-12
_CELL_BLOCK = 1024


def _readonly(values: NDArray) -> NDArray:
    result = values.copy()
    result.flags.writeable = False
    return result


def _checked_counts(values: csr_matrix, rows: int) -> csr_matrix:
    if (
        not isinstance(values, csr_matrix)
        or values.dtype != np.int64
        or values.shape[0] != rows
        or values.shape[1] < 1
        or np.any(values.data < 0)
    ):
        raise ValueError("Require nonnegative int64 CSR counts with one row per coordinate.")
    if sum(int(value) for value in values.data) > np.iinfo(np.int64).max:
        raise ValueError("Combined counts must fit int64 before aggregation.")
    result = values.copy()
    result.sum_duplicates()
    result.sort_indices()
    return result


@dataclass(frozen=True)
class AtomSlice:
    """All-cell spatial atoms and the explicit observed-cell coarsening witness.

    coordinates is finite float64 (k,2), the cluster cell means in stored
    provider units. counts is nonnegative int64 CSR (k,G), with every supplied
    gene in its original order and positive RNA per atom. capacities (k,) are
    cluster cell counts divided by the original number n. cluster_ids is
    int64 (n,), anchor_rows int64 (k,), both referring to the frozen original
    row order; anchor index equals cluster index. Buffers are copied read-only.

    The weights represent separately normalized observed-cell empirical
    measures, not true tissue area, overlap mass or cell identities between
    slices. Cell-to-mean max/RMS distances witness W-infinity/W2 upper bounds
    for these empirical measures, not landmark prediction-error floors.
    """

    coordinates: Array
    counts: csr_matrix
    capacities: Array
    cluster_ids: IndexArray
    anchor_rows: IndexArray
    diagnostics: Diagnostics = field(default_factory=dict)

    def __post_init__(self) -> None:
        z = np.asarray(self.coordinates, dtype=np.float64)
        ids, anchors = np.asarray(self.cluster_ids), np.asarray(self.anchor_rows)
        capacities = np.asarray(self.capacities, dtype=np.float64)
        if z.ndim != 2 or z.shape[1:] != (2,) or len(z) < 1 or not np.isfinite(z).all():
            raise ValueError("Atom coordinates must be finite nonempty (k,2).")
        k = len(z)
        if (
            ids.ndim != 1
            or len(ids) < k
            or ids.dtype != np.int64
            or anchors.shape != (k,)
            or anchors.dtype != np.int64
            or np.any(ids < 0)
            or np.any(ids >= k)
            or np.any(anchors < 0)
            or np.any(anchors >= len(ids))
            or len(np.unique(anchors)) != k
        ):
            raise ValueError("Require valid int64 original-row assignments and unique anchors.")
        sizes = np.bincount(ids, minlength=k)
        if (
            np.any(sizes == 0)
            or capacities.shape != (k,)
            or not np.isfinite(capacities).all()
            or np.any(capacities <= 0)
            or not np.array_equal(capacities, sizes.astype(float) / len(ids))
            or not np.isclose(capacities.sum(), 1, rtol=0, atol=_ATOL)
        ):
            raise ValueError(
                "Capacities must equal each nonempty cluster's observed-cell fraction."
            )
        counts = _checked_counts(self.counts, k)
        if np.any(np.asarray(counts.sum(axis=1)).ravel() <= 0):
            raise ValueError(
                "Every fixed spatial atom must have positive total RNA; do not drop it."
            )
        for buffer in (counts.data, counts.indices, counts.indptr):
            buffer.flags.writeable = False
        for name, values in (
            ("coordinates", z),
            ("capacities", capacities),
            ("cluster_ids", ids),
            ("anchor_rows", anchors),
        ):
            object.__setattr__(self, name, _readonly(values))
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))


def _farthest_points(points: Array, k: int) -> tuple[IndexArray, IndexArray, Array]:
    n = len(points)
    priority = np.lexsort((np.arange(n), points[:, 1], points[:, 0]))
    # Divide before summation to avoid an unnecessary overflow of the sum.
    center = (points / n).sum(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        central_distance = np.sum((points - center) ** 2, axis=1)
    if not np.isfinite(central_distance).all():
        raise ValueError("Coordinate squared distances overflowed; no rescaling is implicit.")
    first = int(priority[np.argmin(central_distance[priority])])
    anchors = np.empty(k, dtype=np.int64)
    ids = np.zeros(n, dtype=np.int64)
    nearest = np.full(n, np.inf)
    for i in range(k):
        row = first if i == 0 else int(priority[np.argmax(nearest[priority])])
        if i and nearest[row] <= 0:
            raise ValueError(
                "Distinct coordinates cannot be separated in squared-distance precision."
            )
        anchors[i] = row
        with np.errstate(over="ignore", invalid="ignore"):
            distance = np.sum((points - points[row]) ** 2, axis=1)
        if not np.isfinite(distance).all():
            raise ValueError("Coordinate squared distances overflowed during fixed FPS.")
        improve = distance < nearest
        ids[improve], nearest[improve] = i, distance[improve]
        # Strict improvement preserves the lowest anchor index at every
        # Voronoi tie. No RNA value or tolerance enters this decision.
    return anchors, ids, nearest


def _dispersion(
    counts: csr_matrix, aggregated: csr_matrix, ids: IndexArray
) -> tuple[Array, IndexArray, IndexArray]:
    cell_rna = np.asarray(counts.sum(axis=1), dtype=np.int64).ravel()
    atom_rna = np.asarray(aggregated.sum(axis=1), dtype=np.int64).ravel()
    atom_p = aggregated.toarray().astype(float) / atom_rna[:, None]
    sqrt_atom = np.sqrt(atom_p)
    values = np.zeros(len(atom_rna))
    for start in range(0, len(ids), _CELL_BLOCK):
        stop = min(start + _CELL_BLOCK, len(ids))
        rna = cell_rna[start:stop]
        p = counts[start:stop].toarray().astype(float)
        np.divide(p, rna[:, None], out=p, where=rna[:, None] > 0)
        affinity = np.sum(np.sqrt(p) * sqrt_atom[ids[start:stop]], axis=1)
        if np.any(affinity > 1 + _ATOL):
            raise ValueError("Cell-to-atom Hellinger affinity exceeded its unit bound.")
        loss = np.where(rna > 0, 1 - np.minimum(affinity, 1.0), 0.0)
        weights = rna.astype(float) / atom_rna[ids[start:stop]]
        values += np.bincount(ids[start:stop], weights=weights * loss, minlength=len(atom_rna))
    if not np.isfinite(values).all() or np.any(values > 1 + _ATOL):
        raise ValueError("RNA-weighted within-atom dispersion exceeded its unit bound.")
    return np.minimum(values, 1.0), cell_rna, atom_rna


def build_spatial_atoms(coords: Array, gene_counts: csr_matrix, atoms: int = 300) -> AtomSlice:
    """Coarsen all original cells into a fixed number of deterministic spatial atoms.

    coords is finite (n,2); counts is nonnegative int64 CSR (n,G). Require
    1<=atoms<=number of distinct observed coordinates; never adapt atom count.
    FPS starts nearest the global cell-coordinate mean. All exact FPS ties
    use coordinate lexicographic order then original row index. Assignment is
    nearest-anchor Voronoi, with all ties to the lowest anchor index. Means
    and capacities use every cell, including zero-RNA cells. Sparse incidence
    multiplication sums all genes and verifies exact integer conservation.

    If any fixed atom has zero RNA, inputs are invalid and ValueError is
    raised; no atom is dropped or moved. Geometry max/RMS errors quantify the
    empirical coarsening witness only. Per-atom expression dispersion is
    sum_cell (cell_RNA/atom_RNA)*H2(cell_composition,atom_composition), with
    zero-RNA cells assigned zero weight and retained in all geometry/capacity
    statistics. Complexity is O(n*k+n*G) arithmetic in the worst case, with
    sparse count storage plus O(k*G+1024*G+n+k) working arrays.
    """
    points = np.asarray(coords, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or len(points) < 1
        or not np.isfinite(points).all()
    ):
        raise ValueError("Require finite nonempty original coordinates of shape (n,2).")
    if not isinstance(atoms, (int, np.integer)) or isinstance(atoms, (bool, np.bool_)) or atoms < 1:
        raise ValueError("The fixed atom count must be a positive integer.")
    k, n = int(atoms), len(points)
    if k > len(np.unique(points, axis=0)):
        raise ValueError(
            "The fixed atom count exceeds the number of distinct observed coordinates."
        )
    counts = _checked_counts(gene_counts, n)
    anchors, ids, nearest_squared = _farthest_points(points, k)
    sizes = np.bincount(ids, minlength=k).astype(np.int64)
    sums = np.zeros((k, 2))
    np.add.at(sums, ids, points)
    means = sums / sizes[:, None]
    if not np.isfinite(means).all():
        raise ValueError("Cell-coordinate means overflowed; no hidden coordinate rescaling.")
    incidence = csr_matrix(
        (np.ones(n, dtype=np.int64), (ids, np.arange(n))), shape=(k, n), dtype=np.int64
    )
    aggregated = (incidence @ counts).tocsr()
    before = np.asarray(counts.sum(axis=0), dtype=np.int64).ravel()
    after = np.asarray(aggregated.sum(axis=0), dtype=np.int64).ravel()
    if not np.array_equal(before, after):
        raise ValueError("Spatial aggregation failed exact per-gene conservation.")
    atom_rna = np.asarray(aggregated.sum(axis=1), dtype=np.int64).ravel()
    if np.any(atom_rna <= 0):
        raise ValueError("A fixed spatial atom has zero RNA; stop without changing anchors.")
    total_before = sum(int(v) for v in counts.data)
    total_after = sum(int(v) for v in aggregated.data)
    if total_before != total_after or int(sizes.sum()) != n:
        raise ValueError("Spatial aggregation failed exact RNA/cell conservation.")
    dispersion, cell_rna, atom_rna = _dispersion(counts, aggregated, ids)
    error_squared = np.sum((points - means[ids]) ** 2, axis=1)
    maximum_by_cluster = np.zeros(k)
    np.maximum.at(maximum_by_cluster, ids, np.sqrt(error_squared))
    cluster_rms = np.sqrt(np.bincount(ids, weights=error_squared, minlength=k) / sizes)
    zero_rna = np.bincount(ids[cell_rna == 0], minlength=k).astype(np.int64)
    diagnostics: Diagnostics = {
        "cells": n,
        "atoms": k,
        "genes": counts.shape[1],
        "anchor_covering_radius": float(np.sqrt(nearest_squared.max())),
        "anchor_rms_error": float(np.sqrt(nearest_squared.mean())),
        "cluster_mean_max_error": float(np.sqrt(error_squared.max())),
        "cluster_mean_rms_error": float(np.sqrt(error_squared.mean())),
        "cluster_max_spatial_errors": maximum_by_cluster.tolist(),
        "cluster_rms_spatial_errors": cluster_rms.tolist(),
        "cluster_cell_counts": sizes.tolist(),
        "cluster_total_rna": atom_rna.tolist(),
        "cluster_rna_weighted_hellinger_dispersion": dispersion.tolist(),
        "rna_weighted_mean_hellinger_dispersion": float(
            np.dot(atom_rna.astype(float) / total_before, dispersion)
        ),
        "atom_uniform_mean_hellinger_dispersion": float(dispersion.mean()),
        "maximum_cluster_hellinger_dispersion": float(dispersion.max()),
        "zero_rna_cells": int(np.sum(cell_rna == 0)),
        "cluster_zero_rna_cells": zero_rna.tolist(),
        "gene_totals_before": before.tolist(),
        "gene_totals_after": after.tolist(),
        "total_rna_before": total_before,
        "total_rna_after": total_after,
        "count_conservation": "PASS",
        "capacity_definition": (
            "cluster_cell_count/original_cell_count, separately normalized per slice"
        ),
        "quantization_scope": (
            "W2/W-infinity witness for observed-cell empirical measure, "
            "not landmark floor or biological area"
        ),
    }
    return AtomSlice(means, aggregated, sizes.astype(float) / n, ids, anchors, diagnostics)


def _geometry(coordinates: Array) -> tuple[Array, float]:
    with np.errstate(over="ignore", invalid="ignore"):
        distances = np.sqrt(
            np.sum((coordinates[:, None, :] - coordinates[None, :, :]) ** 2, axis=2)
        )
    positive = distances[distances > 0]
    if not np.isfinite(distances).all() or not len(positive):
        raise ValueError(
            "Geometry requires finite pair distances and a positive pair-distance median."
        )
    scale = float(np.median(positive))
    return distances / scale, scale


def atom_costs(source: AtomSlice, target: AtomSlice) -> tuple[Array, Array, Array, Diagnostics]:
    """Return ordinary expression and geometric costs for complete atom inputs.

    E has shape (k_source,k_target), the squared Hellinger distance between
    raw aggregated-RNA profiles using all common gene columns. Dx/Dy are
    within-slice Euclidean mean-coordinate distances divided by each slice's
    own median positive pair distance, with no other normalization. Each
    slice needs at least two distinct means. Capacities stay as cell fractions
    and are not recomputed here. Invalid channels, zero RNA, nonfinite costs
    or affinity-bound errors beyond 1e-12 raise ValueError. Only roundoff at
    the mathematical [0,1] Hellinger endpoints is clipped.
    """
    if source.counts.shape[1] != target.counts.shape[1]:
        raise ValueError(
            "Source and target must have the same gene count and caller-verified order."
        )
    source_total = np.asarray(source.counts.sum(axis=1), dtype=np.int64).ravel()
    target_total = np.asarray(target.counts.sum(axis=1), dtype=np.int64).ravel()
    source_p = source.counts.toarray().astype(float) / source_total[:, None]
    target_p = target.counts.toarray().astype(float) / target_total[:, None]
    expression = 1 - np.sqrt(source_p) @ np.sqrt(target_p).T
    if (
        not np.isfinite(expression).all()
        or np.any(expression < -_ATOL)
        or np.any(expression > 1 + _ATOL)
    ):
        raise ValueError("Squared Hellinger expression costs exceeded their unit bounds.")
    expression = np.clip(expression, 0.0, 1.0)
    dx, scale_x = _geometry(source.coordinates)
    dy, scale_y = _geometry(target.coordinates)
    return (
        expression,
        dx,
        dy,
        {
            "expression_cost": "squared_hellinger_all_raw_aggregated_gene_profiles",
            "source_positive_pair_distance_median": scale_x,
            "target_positive_pair_distance_median": scale_y,
            "geometry_normalization": (
                "each_slice_Euclidean_distance/own_positive_pair_distance_median"
            ),
            "capacity_definition": "preserved observed-cell cluster fractions; not biological area",
            "genes": source.counts.shape[1],
        },
    )
