"""Frozen graph, hard scoring and bilinear certificate functions for the Visium replay."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, permutations
from typing import Any, Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]

IntArray: TypeAlias = NDArray[np.int64]
FloatArray: TypeAlias = NDArray[np.float64]
FALLBACK_LIMIT = 256
BATCH_SIZE = 4096


def bind_endpoint_rows(
    retained_h5_rows: IntArray,
    raw_endpoint_rows: Sequence[int],
    graph_endpoint_rows: Sequence[int] | None = None,
) -> IntArray:
    """Map raw H5 observation rows to positions in the retained graph order.

    Raw row IDs are not array positions after discarded observations are removed.
    An explicitly stored graph selector is accepted only when the raw identities
    agree exactly, including order. Missing or ambiguous identities raise ValueError.
    """
    raw = np.asarray(raw_endpoint_rows)
    if (
        retained_h5_rows.ndim != 1
        or retained_h5_rows.dtype.kind not in "iu"
        or raw.ndim != 1
        or raw.dtype.kind not in "iu"
        or len(set(retained_h5_rows.tolist())) != len(retained_h5_rows)
    ):
        raise ValueError("Expected unique retained integer observation rows and integer endpoints.")
    inverse = {int(value): i for i, value in enumerate(retained_h5_rows)}
    if any(int(value) not in inverse for value in raw):
        raise ValueError("An endpoint is missing from the retained graph observations.")
    expected = np.asarray([inverse[int(value)] for value in raw], dtype=np.int64)
    if graph_endpoint_rows is not None:
        actual = np.asarray(graph_endpoint_rows)
        if (
            actual.shape != expected.shape
            or actual.dtype.kind not in "iu"
            or not np.array_equal(actual, expected)
        ):
            raise ValueError("Stored graph endpoints disagree with the raw observation identities.")
    return expected


def graph_from_array(lattice: IntArray) -> tuple[Any, FloatArray]:
    """Make the undirected KNN5 union in array-pitch units, with exact lattice ties."""
    n = len(lattice)
    if n <= 5 or lattice.shape != (n, 2) or len(set(lattice.sum(axis=1) % 2)) != 1:
        raise ValueError("Invalid Visium lattice")
    neighbors = np.empty((n, 5), dtype=np.int64)
    index = np.arange(n, dtype=np.int64)
    for i, location in enumerate(lattice):
        delta = lattice - location
        squared = 3 * delta[:, 0] ** 2 + delta[:, 1] ** 2
        squared[i] = np.iinfo(np.int64).max
        threshold = np.partition(squared, 4)[4]
        candidates = index[squared <= threshold]
        order = np.lexsort((candidates, squared[candidates]))
        neighbors[i] = candidates[order[:5]]
    src, dst = np.repeat(index, 5), neighbors.ravel()
    delta = lattice[src] - lattice[dst]
    weight = np.sqrt(3 * delta[:, 0] ** 2 + delta[:, 1] ** 2) / 2
    if np.any(weight <= 0):
        raise ValueError("Duplicate coordinates or self-edge")
    directed = csr_matrix((weight, (src, dst)), shape=(n, n))
    graph = directed.maximum(directed.T).tocsr()
    graph.sort_indices()
    xy = np.column_stack((lattice[:, 1] / 2, lattice[:, 0] * (np.sqrt(3) / 2)))
    return graph, xy


def graph_distances(
    graph: csr_matrix, domain: NDArray[np.int64], rows: list[int], scale: float
) -> NDArray[np.float64]:
    """Return shortest paths in original pitch units divided by the frozen scale."""
    positions = np.searchsorted(domain, rows)
    if np.any(positions >= len(domain)) or np.any(domain[positions] != rows):
        raise ValueError("Frozen endpoint missing from path domain.")
    distance = dijkstra(graph[domain][:, domain], directed=True, indices=positions)[:, positions]
    output: NDArray[np.float64] = np.minimum(distance, distance.T) / scale
    if not np.isfinite(output).all() or np.any(output[np.triu_indices(len(rows), 1)] <= 0):
        raise ValueError("Expected a finite distance table with positive off-diagonal entries.")
    return output


def independent_vertices() -> NDArray[np.int64]:
    """Use ordered targets from all eight indices, then take each source subset."""
    targets = np.asarray(list(permutations(range(8), 4)), dtype=np.int64)
    sources = np.asarray(list(combinations(range(8), 4)), dtype=np.int64)
    return (8 * sources[:, None, :] + targets[None, :, :]).reshape(-1, 4)


def hard_losses(
    x: NDArray[np.float64], y: NDArray[np.float64], edges: NDArray[np.int64]
) -> tuple[NDArray[np.object_], int]:
    """Use the upper triangle of the four selected edge pairs, independent of the kernel."""
    dx, dy = [[float(value).as_integer_ratio() for value in matrix.ravel()] for matrix in (x, y)]
    base = max(d for _, d in dx + dy)
    scaled_x = np.asarray([n * (base // d) for n, d in dx], dtype=object).reshape(8, 8)
    scaled_y = np.asarray([n * (base // d) for n, d in dy], dtype=object).reshape(8, 8)
    row, col = edges // 8, edges % 8
    result = np.zeros(len(edges), dtype=object)
    for left, right in combinations(range(4), 2):
        residual = scaled_x[row[:, left], row[:, right]] - scaled_y[col[:, left], col[:, right]]
        result += residual**2
    return result, 8 * base**2


def kernel_integers(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> tuple[NDArray[np.object_], int]:
    """Convert paired distance matrices to a squared-loss kernel with exact scale."""
    if (
        source.shape != target.shape
        or source.ndim != 2
        or source.shape[0] != source.shape[1]
        or not np.isfinite([source, target]).all()
    ):
        raise ValueError("Expected same-size, finite, square paired distance matrices.")
    values = [float(item).as_integer_ratio() for item in np.concatenate((source, target)).flat]
    scale = max(denominator for _, denominator in values)
    items = np.asarray([n * (scale // d) for n, d in values], dtype=object)
    dx, dy = items.reshape(2, *source.shape)
    delta = dx[:, None, :, None] - dy[None, :, None, :]
    return delta.reshape(source.size, source.size) ** 2, scale**2


def audit(
    kernel: NDArray[np.object_],
    scale: int,
    edges: NDArray[np.int64],
    reference: list[int],
    size: int,
) -> dict[str, Any]:
    """Check all hard diagonals and a sufficient cross-term bound for the soft domain."""
    mass = edges.shape[1]
    divisor = scale * mass**2
    value = int(kernel[np.ix_(reference, reference)].sum())
    smallest_other: int | None = None
    ambiguous = []
    tied = 0
    result: dict[str, Any] = {"reference_exact": str(Fraction(value, divisor))}
    for offset in range(0, len(edges), BATCH_SIZE):
        block = edges[offset : offset + BATCH_SIZE]
        potentials = kernel[block].sum(axis=1)
        diagonals = potentials[np.arange(len(block))[:, None], block].sum(axis=1)
        tied += int(np.count_nonzero(diagonals == value))
        other = ~np.all(block == reference, axis=1)
        if np.any(other):
            block_best = int(min(diagonals[other]))
            smallest_other = (
                block_best if smallest_other is None else min(smallest_other, block_best)
            )
        costs = potentials.reshape(len(block), size, size)
        row = np.sort(costs.min(axis=2), axis=1)[:, :mass].sum(axis=1)
        col = np.sort(costs.min(axis=1), axis=1)[:, :mass].sum(axis=1)
        ambiguous.extend((np.flatnonzero(np.maximum(row, col) < value) + offset).tolist())
    if smallest_other is None or tied == 0:
        raise ValueError("Reference must appear in an enumerated set with at least one competitor.")
    result.update(
        vertices=len(edges),
        reference_loss=float(Fraction(value, divisor)),
        hard_reference_ties=tied,
        hard_other_min_gap_exact=str(Fraction(smallest_other - value, divisor)),
        hard_other_min_gap=float(Fraction(smallest_other - value, divisor)),
        ambiguous_vertices=len(ambiguous),
        exact_fallbacks=0,
    )
    if smallest_other < value:
        for block_offset in range(0, len(edges), BATCH_SIZE):
            block = edges[block_offset : block_offset + BATCH_SIZE]
            diagonal = kernel[block[:, :, None], block[:, None, :]].sum(axis=(1, 2))
            best = np.flatnonzero(diagonal == smallest_other)
            if best.size:
                return dict(result, status="disproven_hard", witness_plan=block[best[0]].tolist())
        raise ValueError("Exact hard witness was not reidentified.")

    # A strictly negative directional derivative from R supplies an explicit soft witness.
    reference_field = kernel[reference].sum(axis=0)
    reference_cross = reference_field[edges].sum(axis=1)
    index = int(np.argmin(reference_cross))
    diff = int(reference_cross[index]) - value
    if diff < 0:
        plan = edges[index]
        curvature = int(kernel[np.ix_(plan, plan)].sum()) - value - 2 * diff
        step = min(Fraction(1), Fraction(-diff, curvature)) if curvature > 0 else Fraction(1)
        witness_gap = (2 * step * diff + step**2 * curvature) / divisor
        if witness_gap >= 0:
            raise ValueError("Soft segment witness did not improve the objective.")
        return dict(
            result,
            status="disproven_soft",
            witness_plan=plan.tolist(),
            witness_step_exact=str(step),
            witness_gap_exact=str(witness_gap),
        )

    for index in ambiguous[:FALLBACK_LIMIT]:
        field = kernel[edges[index]].sum(axis=0)
        gap = int(min(field[edges].sum(axis=1))) - value
        result["exact_fallbacks"] += 1
        if gap < 0:
            return dict(
                result,
                status="inconclusive_cross_term",
                first_cross_gap_exact=str(Fraction(gap, divisor)),
            )
    if result["exact_fallbacks"] < len(ambiguous):
        return dict(result, status="inconclusive_budget")
    return dict(result, status="certified_unique_soft" if tied == 1 else "certified_nonunique_soft")
