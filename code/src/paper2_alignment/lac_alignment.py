"""Spatial slice adapter for the frozen P10-2 LAC-OT cost and certified LP."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.lac_ot import AdaptiveCost, covariance_patches
from paper2_alignment.local_geometry_ot import (
    Array,
    LinearPlan,
    Neighborhoods,
    bounded_cost,
    estimate_cardinality,
    expression_discrepancy,
    geometry_costs,
    solve,
)
from paper2_alignment.p07_inputs import log_expression


@dataclass(frozen=True)
class SpatialSlice:
    """Observed spots, with expression rows and coordinate rows in spot_ids order.

    expression is a dense or CSR (spots, genes) matrix. Coordinates are Cartesian
    (spots, 2), in any consistent within-slice length unit. IDs must be unique.
    Array row/column indices from a hexagonal array require prior conversion.
    """

    expression: Array | csr_matrix
    coordinates: Array
    gene_ids: tuple[str, ...]
    spot_ids: tuple[str, ...]


@dataclass(frozen=True)
class AlignmentResult:
    """Full candidate coupling, frozen cost, ordered identities and mass accounting.

    Positive plan entries are weighted matches. With fractional or nonuniform
    capacities these need not form a one-to-one assignment. Residual mass is
    reported for every node, separately from fully untransported nodes.
    """

    transport: LinearPlan
    design: AdaptiveCost
    genes: tuple[str, ...]
    expression_cost: Array
    source_capacity: Array
    target_capacity: Array
    mass: float
    estimated_count: int | None

    @property
    def source_residual(self) -> Array:
        """Return source capacity minus row mass, in input capacity units."""
        return self.source_capacity - self.transport.plan.sum(axis=1)

    @property
    def target_residual(self) -> Array:
        """Return target capacity minus column mass, in input capacity units."""
        return self.target_capacity - self.transport.plan.sum(axis=0)


def _validated(section: SpatialSlice) -> csr_matrix:
    x = np.asarray(section.coordinates, dtype=float)
    if x.shape != (len(section.spot_ids), 2) or not np.isfinite(x).all() or len(x) < 6:
        raise ValueError("Each slice requires at least six finite Cartesian coordinate rows.")
    for ids in (section.spot_ids, section.gene_ids):
        if not ids or any(not isinstance(s, str) or not s.strip() for s in ids):
            raise ValueError("Spot and gene IDs must be nonempty strings.")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate IDs require explicit upstream resolution.")
    values = csr_matrix(section.expression, dtype=np.float64, copy=True)
    values.check_format(full_check=True)
    if not values.has_canonical_format:
        raise ValueError("Sparse expression must have sorted unique column entries per row.")
    if values.shape != (len(x), len(section.gene_ids)) or not np.isfinite(values.data).all():
        raise ValueError("Expression shape/values disagree with the supplied identities.")
    return values


def prepare_expression(
    source: SpatialSlice,
    target: SpatialSlice,
    expression_mode: Literal["counts", "preprocessed"],
) -> tuple[csr_matrix, csr_matrix, tuple[str, ...]]:
    """Validate slices and join observed expression by exact shared gene IDs.

    Returns sparse (n_source, g), (n_target, g) matrices and their common gene order.
    Counts are library-normalized before intersection. Zero-library rows, invalid
    identities, dimensions or values raise ValueError. Labels are never consumed.
    """
    x, y = _validated(source), _validated(target)
    if expression_mode not in ("counts", "preprocessed"):
        raise ValueError("Declare counts or preprocessed expression.")
    if expression_mode == "counts":
        for matrix in (x, y):
            if np.any(matrix.data < 0):
                raise ValueError("Counts must be nonnegative.")
        x, y = log_expression(x), log_expression(y)
    genes = tuple(sorted(set(source.gene_ids) & set(target.gene_ids)))
    if not genes:
        raise ValueError("No common gene IDs.")
    aligned = []
    for section, matrix in ((source, x), (target, y)):
        lookup = {gene: i for i, gene in enumerate(section.gene_ids)}
        aligned.append(matrix[:, [lookup[g] for g in genes]])
    return aligned[0], aligned[1], genes


def align_slices(
    source: SpatialSlice,
    target: SpatialSlice,
    *,
    expression_mode: Literal["counts", "preprocessed"],
    mass: float | None = None,
    source_capacity: Array | None = None,
    target_capacity: Array | None = None,
    block_size: int = 16,
    max_pairs: int = 4_000_000,
) -> AlignmentResult:
    """Align observed slices with frozen K=5, ridge=1e-5, gate=1e-4 and weight=0.5.

    Counts use existing log1p(10000*count/library) on the complete supplied gene
    universe before exact shared-ID intersection. Preprocessed features are used
    verbatim and can be signed. No feature selection or labels enter prediction.
    Default capacities are 1/max(n_source,n_target) per spot on BOTH sides.
    None mass uses the frozen RMS 0.34 gate maximum-cardinality estimate in these
    equal-atom units. Custom capacities require explicitly supplied mass.
    Raises ValueError for invalid inputs or resource limits, RuntimeError if the
    reused LP fails its feasibility or dual-gap certificate (tolerance 1e-8).
    Dense pair costs and the LP remain quadratic in spot count. Blocking bounds
    transient feature/edge broadcasts without changing candidates or geometry.
    """
    x, y, genes = prepare_expression(source, target, expression_mode)
    n, m = x.shape[0], y.shape[0]
    if type(block_size) is not int or not 1 <= block_size <= 128:
        raise ValueError("block_size must be an integer in [1, 128].")
    if type(max_pairs) is not int or max_pairs <= 0 or max(n, m) ** 2 > max_pairs:
        raise ValueError("Dense transport/neighborhood budget exceeded; no implicit subsampling.")
    atom = 1.0 / max(n, m)
    if (source_capacity is None) != (target_capacity is None):
        raise ValueError("Supply both capacity vectors or neither.")
    a = np.full(n, atom) if source_capacity is None else np.asarray(source_capacity, dtype=float)
    b = np.full(m, atom) if target_capacity is None else np.asarray(target_capacity, dtype=float)
    if (
        a.shape != (n,)
        or b.shape != (m,)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(a < 0)
        or np.any(b < 0)
    ):
        raise ValueError("Capacities must be finite nonnegative vectors in common mass units.")
    if mass is None and source_capacity is not None:
        raise ValueError("The frozen cardinality mass proxy requires default equal atoms.")
    if mass is not None and (
        not np.isfinite(mass) or not 0 <= mass <= min(a.sum(), b.sum()) + 1e-12
    ):
        raise ValueError("Supplied mass is outside the capacity bounds.")
    raw = np.empty((n, m))
    # Limit the direct feature-difference temporary to about 8 million doubles.
    batch = min(block_size, max(1, int(np.sqrt(8_000_000 / len(genes)))))
    for i, j in product(range(0, n, batch), range(0, m, batch)):
        raw[i : i + batch, j : j + batch] = expression_discrepancy(
            x[i : i + batch].toarray(), y[j : j + batch].toarray()
        )
    if mass is None:
        count = estimate_cardinality(raw, 0.34)
        transported = float(count * atom)
    else:
        count = None
        transported = float(mass)
    expression = bounded_cost(raw)
    sx, sy = (
        covariance_patches(np.asarray(s.coordinates, dtype=float), 5, 1e-5, 1e-4)
        for s in (source, target)
    )
    geometry = np.empty_like(expression)
    for i, j in product(range(0, n, block_size), range(0, m, block_size)):
        _, geometry[i : i + block_size, j : j + block_size] = geometry_costs(
            Neighborhoods(sx.members[i : i + block_size], sx.distances[i : i + block_size]),
            Neighborhoods(sy.members[j : j + block_size], sy.distances[j : j + block_size]),
        )
    eligible = sx.valid[:, None] & sy.valid[None, :]
    cost = np.where(eligible, 0.5 * expression + 0.5 * geometry, expression)
    design = AdaptiveCost(cost, geometry, eligible, sx, sy)
    result = solve(cost, a, b, transported)
    return AlignmentResult(result, design, genes, expression, a, b, transported, count)
