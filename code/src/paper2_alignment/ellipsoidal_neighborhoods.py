"""Exact families of centered ellipsoidal neighborhoods in two dimensions."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Point: TypeAlias = tuple[Fraction, Fraction]
Polygon: TypeAlias = tuple[Point, ...]
Halfplane: TypeAlias = tuple[int, int, int]
IntegerPoint: TypeAlias = tuple[int, int]
_SQUARE: Polygon = tuple(
    (Fraction(x), Fraction(y)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
)


def _integer_offsets(offsets: NDArray[np.float64]) -> list[IntegerPoint]:
    """Represent all binary64 points exactly with one common dyadic scale."""
    ratios = [[value.as_integer_ratio() for value in row] for row in offsets.tolist()]
    scale = max(denominator for row in ratios for _, denominator in row)
    points = []
    for row in ratios:
        u, v = [numerator * (scale // denominator) for numerator, denominator in row]
        points.append((u, v))
    return points


def _validated_offsets(offsets: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    raw = np.asarray(offsets)
    if raw.dtype.kind == "c":
        raise ValueError("Expected a finite offset array of shape (m, 2).")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
        raise ValueError("Expected a finite offset array of shape (m, 2).")
    if (
        not isinstance(k, (int, np.integer))
        or isinstance(k, (bool, np.bool_))
        or not 0 <= k <= len(array)
    ):
        raise ValueError("Subset size must be an integer between zero and the pool size.")
    return array


def _clip(polygon: Polygon, constraint: Halfplane) -> Polygon:
    """Clip a positive-area polygon, returning empty for zero-area intersections."""
    a, b, c = constraint
    values = [a * x + b * y + c for x, y in polygon]
    if min(values) >= 0:
        return ()
    if max(values) <= 0:
        return polygon

    clipped = []
    for index, (point, value) in enumerate(zip(polygon, values)):
        prior, prior_value = polygon[index - 1], values[index - 1]
        if (prior_value < 0 < value) or (value < 0 < prior_value):
            weight = prior_value / (prior_value - value)
            clipped.append(
                (
                    prior[0] + weight * (point[0] - prior[0]),
                    prior[1] + weight * (point[1] - prior[1]),
                )
            )
        if value <= 0:
            clipped.append(point)
    return tuple(clipped)


def _boundary_intersects_open_disk(polygon: Polygon) -> bool:
    """Check vertices and perpendicular edge projections using exact squared lengths."""
    for index, (x, y) in enumerate(polygon):
        norm = x * x + y * y
        if norm < 1:
            return True
        previous_x, previous_y = polygon[index - 1]
        dx, dy = previous_x - x, previous_y - y
        length = dx * dx + dy * dy
        projection = -(x * dx + y * dy)
        if 0 < projection < length and (norm - 1) * length < projection * projection:
            return True
    return False


def _strict_feasible(constraints: list[Halfplane]) -> bool:
    if all(c < 0 for _, _, c in constraints):
        return True

    polygon = _SQUARE
    origin_feasible = True
    for a, b, c in constraints:
        if c * c >= a * a + b * b:
            # With strict inequalities, tangency and equal quadratic forms fail too.
            if c >= 0:
                return False
            continue
        origin_feasible &= c <= 0
        polygon = _clip(polygon, (a, b, c))
        if not polygon:
            return False
    return origin_feasible or _boundary_intersects_open_disk(polygon)


def ellipsoidal_subsets(offsets: NDArray[np.float64], k: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate strict K-neighbor sets under all centered SPD quadratic metrics.

    Parameters
    ----------
    offsets
        Finite array of shape (m, 2). Rows are pool offsets from a fixed root,
        in a common coordinate unit. A metric compares squared distances.
    k
        Number of selected rows, between zero and m inclusive.

    Returns
    -------
    tuple of tuple of int
        Lexicographically ordered subsets of original row indices. A subset
        is included when every selected distance is strictly less than every
        omitted distance for some positive definite metric. Ties within either
        group are allowed. The empty and full subsets satisfy this vacuously.

    Raises
    ------
    ValueError
        If the shape, finiteness or subset size is invalid.

    Notes
    -----
    Trace-one metrics are parameterized by the open disk x**2 + y**2 < 1.
    For each subset, the strict distance comparisons give halfplanes in the
    disk. The closed clipped polygon must have positive area and intersect
    the open disk. Any point of that intersection can be moved towards an
    interior point to satisfy all nonconstant comparisons strictly.
    Comparisons are exact for the binary64 values represented by the input.
    With L = k * (m - k) comparisons, clipping takes O(L**2) rational
    operations per subset, and the working polygon uses O(L) vertices.
    """
    array = _validated_offsets(offsets, k)
    size = len(array)
    if k in (0, size):
        return (tuple(range(int(k))),)

    # Affine coefficients of twice each trace-normalized squared distance.
    features = [(u * u - v * v, 2 * u * v, u * u + v * v) for u, v in _integer_offsets(array)]
    accepted = []
    for subset in combinations(range(size), int(k)):
        chosen = set(subset)
        excluded = [row for row in range(size) if row not in chosen]
        constraints = []
        for i in subset:
            a, b, c = features[i]
            for j in excluded:
                u, v, w = features[j]
                constraints.append((a - u, b - v, c - w))
        if _strict_feasible(constraints):
            accepted.append(subset)
    return tuple(accepted)


def _orientation(a: IntegerPoint, b: IntegerPoint, c: IntegerPoint) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _symmetric_hull(points: list[IntegerPoint]) -> list[IntegerPoint]:
    vertices = sorted(set(points) | {(-x, -y) for x, y in points})
    if len(vertices) <= 1:
        return vertices

    def half(ordered: list[IntegerPoint]) -> list[IntegerPoint]:
        chain: list[IntegerPoint] = []
        for point in ordered:
            while len(chain) >= 2 and _orientation(chain[-2], chain[-1], point) <= 0:
                chain.pop()
            chain.append(point)
        return chain[:-1]

    return half(vertices) + half(vertices[::-1])


def _inside_closed_hull(point: IntegerPoint, hull: list[IntegerPoint]) -> bool:
    if len(hull) == 1:
        return point == hull[0]
    if len(hull) == 2:
        start, stop = hull
        within_bounds = all(
            min(a, b) <= value <= max(a, b) for a, b, value in zip(start, stop, point)
        )
        return within_bounds and _orientation(start, stop, point) == 0
    return all(_orientation(hull[i - 1], vertex, point) >= 0 for i, vertex in enumerate(hull))


def symmetric_convex_subsets(offsets: NDArray[np.float64], k: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate strict K-neighbor sets under centered symmetric convex neighborhoods.

    Inputs, return ordering and validation match ``ellipsoidal_subsets``.
    A set is accepted exactly when its closed absolute convex hull contains
    no omitted offset, including on its boundary. Such a hull can be slightly
    thickened into a full-dimensional symmetric convex neighborhood without
    crossing any omitted point. The test uses exact integer orientations in
    binary64 coordinates, including for collinear or zero-valued hulls.

    Every ellipsoidal subset is accepted here. This rule is also sufficient
    for a single omitted point, by strict separation from the hull followed
    by a positive definite perturbation of the rank-one separating metric.
    """
    array = _validated_offsets(offsets, k)
    size = len(array)
    if k in (0, size):
        return (tuple(range(int(k))),)

    points = _integer_offsets(array)
    accepted = []
    for subset in combinations(range(size), int(k)):
        chosen = set(subset)
        hull = _symmetric_hull([points[row] for row in subset])
        if all(
            not _inside_closed_hull(point, hull)
            for row, point in enumerate(points)
            if row not in chosen
        ):
            accepted.append(subset)
    return tuple(accepted)
