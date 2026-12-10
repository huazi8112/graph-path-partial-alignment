"""Exact box uncertainty certificates for saved paired landmark errors."""

from __future__ import annotations

from fractions import Fraction as F
from math import isqrt
from typing import Sequence

Point = tuple[F, F]
GridPoint = tuple[int, int]
Interval = tuple[F, F]


def _clip(polygon: list[Point], a: int, b: int, bound: int) -> list[Point]:
    result = []
    prev_x, prev_y = polygon[-1]
    before = a * prev_x + b * prev_y - bound
    for x, y in polygon:
        after = a * x + b * y - bound
        if (before > 0) != (after > 0):
            ratio = before / (before - after)
            result.append((prev_x + ratio * (x - prev_x), prev_y + ratio * (y - prev_y)))
        if after <= 0:
            result.append((x, y))
        prev_x, prev_y, before = x, y, after
    return result


def reachable_atoms(
    sites: Sequence[GridPoint],
    center: GridPoint,
    radius: int,
) -> dict[int, Point]:
    """Return every closed nearest-site cell intersecting the integer-grid source box.

    Values are exact witnesses in grid units relative to center. Boundary ties are retained.
    """
    if not sites or radius < 0:
        raise ValueError("Expected observed sites and a nonnegative box half-width.")
    coordinates = [(x - center[0], y - center[1]) for x, y in sites]
    norms = [x * x + y * y for x, y in coordinates]
    order = sorted(range(len(sites)), key=norms.__getitem__)
    if radius == 0:
        return {i: (F(0), F(0)) for i in order if norms[i] == norms[order[0]]}
    bound = F(radius)
    corners = [(-bound, -bound), (bound, -bound), (bound, bound), (-bound, bound)]
    answer = {}
    for index, (ix, iy) in enumerate(coordinates):
        cell = corners
        for neighbor in order:
            jx, jy = coordinates[neighbor]
            a, b = 2 * (jx - ix), 2 * (jy - iy)
            shift = norms[neighbor] - norms[index]
            limit = radius * (abs(a) + abs(b))
            if shift < -limit:
                cell = []
                break
            if shift < limit:
                cell = _clip(cell, a, b, shift)
                if not cell:
                    break
        if cell:
            answer[index] = cell[0]
    if not answer:
        raise ArithmeticError("The source box has no attainable nearest cell.")
    return answer


def sqrt_bounds(value: F, bits: int) -> Interval:
    """Enclose a nonnegative rational square root with outward binary rounding."""
    if value < 0 or bits < 1:
        raise ValueError("Expected a nonnegative radicand and positive bit depth.")
    scale = 1 << bits
    scaled = value * scale * scale
    lower = isqrt(scaled.numerator // scaled.denominator)
    upper = lower + int(lower * lower != scaled)
    return F(lower, scale), F(upper, scale)


def _distances(offset: Point, radius: F, bits: int) -> Interval:
    low = sum(max(F(0), abs(value) - radius) ** 2 for value in offset)
    high = sum((abs(value) + radius) ** 2 for value in offset)
    return sqrt_bounds(F(low), bits)[0], sqrt_bounds(F(high), bits)[1]


def paired_lower(
    selected: Point,
    initial: Point,
    target: Point,
    radius: F,
    bits: int,
) -> tuple[F, F, F]:
    """Return lower bounds for independent distance, common distance, and squared contrast.

    The independent distance bound shares the source atom while letting the two target
    locations vary separately. The common bounds use one target location for both plans.
    """
    if radius < 0:
        raise ValueError("Expected a nonnegative target box half-width.")
    if selected == initial:
        offset = (selected[0] - target[0], selected[1] - target[1])
        lo, hi = _distances(offset, radius, bits)
        return lo - hi, F(0), F(0)
    a = (selected[0] - target[0], selected[1] - target[1])
    b = (initial[0] - target[0], initial[1] - target[1])
    delta = (a[0] - b[0], a[1] - b[1])
    initial_difference = (a[0] * a[0] + a[1] * a[1]) - (b[0] * b[0] + b[1] * b[1])
    minimum = initial_difference - 2 * radius * (abs(delta[0]) + abs(delta[1]))
    alo, ahi = _distances(a, radius, bits)
    blo, bhi = _distances(b, radius, bits)
    chord_lo, chord_hi = sqrt_bounds(delta[0] ** 2 + delta[1] ** 2, bits)
    denominator = ahi + bhi if minimum >= 0 else max(chord_lo, alo + blo)
    independent = alo - bhi
    ratio = minimum / denominator if denominator > 0 else -chord_hi
    return independent, max(independent, ratio, -chord_hi), minimum
