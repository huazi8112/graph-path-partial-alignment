"""Sharp boxed distance contrast with exact nearest-site tie handling."""

from __future__ import annotations

from fractions import Fraction as F
from typing import Sequence

from paper2_alignment.landmark_uncertainty import GridPoint, Point, _clip, sqrt_bounds


def actual_source_witness(
    sites: Sequence[GridPoint],
    center: GridPoint,
    index: int,
    radius: int,
) -> Point | None:
    """Find a relative integer-grid box witness for the lowest-index nearest rule."""
    if radius < 0 or not 0 <= index < len(sites):
        raise ValueError("Invalid source index or box.")
    r = F(radius)
    polygon = [(-r, -r), (-r, r), (r, r), (r, -r)]
    local = [(x - center[0], y - center[1]) for x, y in sites]
    norms = [x * x + y * y for x, y in local]
    x, y = local[index]
    constraints = [
        (2 * (u - x), 2 * (v - y), norms[j] - norms[index]) for j, (u, v) in enumerate(local)
    ]
    for a, b, c in constraints:
        width = radius * (abs(a) + abs(b))
        if c < -width:
            return None
        if c < width:
            polygon = _clip(polygon, a, b, c)
            if not polygon:
                return None
    vertices = tuple(dict.fromkeys(polygon))
    point = (
        sum((v[0] for v in vertices), F(0)) / len(vertices),
        sum((v[1] for v in vertices), F(0)) / len(vertices),
    )
    if any(a * point[0] + b * point[1] >= c for a, b, c in constraints[:index]):
        return None
    return point


def _distance_squared(a: Point, b: Point) -> F:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def target_minimum(
    selected: Point,
    initial: Point,
    center: Point,
    radius: F,
    bits: int,
) -> tuple[F, F, Point]:
    """Enclose the global minimum of the paired Euclidean difference on a target box.

    The returned point achieves the upper endpoint up to outward rounding.
    """
    if radius < 0:
        raise ValueError("Expected a nonnegative target box half-width.")
    if selected == initial:
        return F(0), F(0), center
    candidates: set[Point] = set()
    for axis in (0, 1):
        other = 1 - axis
        low, high = center[axis] - radius, center[axis] + radius
        a, b = selected[axis], initial[axis]
        for fixed in (center[other] - radius, center[other] + radius):
            alpha = abs(fixed - selected[other])
            beta = abs(fixed - initial[other])
            values = {low, high}
            if not alpha and low <= a <= high:
                values.add(a)
            if not beta and low <= b <= high:
                values.add(b)
            if alpha and beta and alpha != beta:
                stationary = (beta * a - alpha * b) / (beta - alpha)
                if low <= stationary <= high:
                    values.add(stationary)
            candidates.update((value, fixed) if axis == 0 else (fixed, value) for value in values)
    evaluations = []
    for point in sorted(candidates):
        a_low, a_high = sqrt_bounds(_distance_squared(selected, point), bits)
        b_low, b_high = sqrt_bounds(_distance_squared(initial, point), bits)
        evaluations.append((a_low - b_high, a_high - b_low, point))
    upper, point = min((hi, point) for _, hi, point in evaluations)
    return min(lo for lo, _, _ in evaluations), upper, point
