"""Finite rational readback for the analytic shortcut threshold."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product
from math import comb

Edge = tuple[int, int]
Matrix = list[list[Fraction]]


def distances(k: int, leg: Fraction) -> tuple[Matrix, Matrix, Fraction, Fraction]:
    """Return direct shortest paths, rank spacing and the frozen private offset."""
    n = 2 * k
    spacing = Fraction(1, 10 * comb(k, 2))
    shift = spacing**2 / (48000 * (k - 1))
    source = [[Fraction(0 if i == j else 7) for j in range(n + 1)] for i in range(n + 1)]
    target = [[Fraction(0 if i == j else 8) for j in range(n)] for i in range(n)]
    for rank, (i, j) in enumerate(combinations(range(k), 2)):
        source[i][j] = source[j][i] = target[i][j] = target[j][i] = 6 + rank * spacing
        source[k + i][k + j] = source[k + j][k + i] = 5 + rank * spacing
        target[k + i][k + j] = target[k + j][k + i] = 5 + rank * spacing + shift
    for i in (0, 1):
        source[n][i] = source[i][n] = leg
    source[0][1] = source[1][0] = min(Fraction(6), 2 * leg)
    for matrix in (source, target):
        assert all(
            matrix[i][j] <= matrix[i][v] + matrix[v][j]
            for i, j, v in product(range(len(matrix)), repeat=3)
        )
    return source, target, spacing, shift


def score(source: Matrix, target: Matrix, power: int, weights: dict[Edge, Fraction]) -> Fraction:
    """Return the unnormalized ordered quadratic loss."""
    return sum(
        (
            (source[i][a] ** power - target[j][b] ** power) ** 2 * x * y
            for ((i, j), x), ((a, b), y) in product(weights.items(), repeat=2)
        ),
        Fraction(0),
    )


def check_graph(
    source: Matrix, target: Matrix, power: int, k: int, spacing: Fraction, shift: Fraction
) -> None:
    """Check the small-residual blocks and the stricter compatibility degrees."""
    edges = tuple(product(range(len(source)), range(len(target))))
    true = {(i, i) for i in range(k)}
    private = {(i, i) for i in range(k, 2 * k)}
    outside_degree = dict.fromkeys(set(edges) - true - private, 0)
    compatible = dict.fromkeys(set(edges) - true, 0)
    for left, right in combinations(edges, 2):
        i, j = left
        a, b = right
        residual = abs(source[i][a] ** power - target[j][b] ** power)
        if residual < spacing / 2:
            assert (left in true) == (right in true)
            assert (left in private) == (right in private)
            if left in outside_degree:
                outside_degree[left] += 1
                outside_degree[right] += 1
        if residual <= shift / 2 and left not in true:
            assert right in compatible
            compatible[left] += 1
            compatible[right] += 1
    assert max(outside_degree.values()) <= 1
    assert max(compatible.values()) <= 1


def check_case(k: int, power: int) -> dict[str, int | str]:
    """Bracket the exact root and check the transition and mixed-plan costs."""
    sx, sy, spacing, shift = distances(k, Fraction(2))
    true = {(i, i): Fraction(1) for i in range(k)}
    private = {(i, i): Fraction(1) for i in range(k, 2 * k)}
    private_loss = score(sx, sy, power, private)
    u = sum(
        ((sy[i][j] ** power - sx[i][j] ** power) ** 2 for i, j in combinations(range(k, 2 * k), 2)),
        Fraction(0),
    )
    assert private_loss == 2 * u > 0

    low, high = Fraction(4), Fraction(6)
    for _ in range(64):
        middle = (low + high) / 2
        if (6**power - middle**power) ** 2 > u:
            low = middle
        else:
            high = middle
    assert (6**power - low**power) ** 2 > u >= (6**power - high**power) ** 2
    points = {
        Fraction(4),
        Fraction(6),
        low,
        high,
        *(sy[i][j] for i, j in combinations(range(k, 2 * k), 2)),
    }
    for length in points:
        s, t, _, _ = distances(k, length / 2)
        check_graph(s, t, power, k, spacing, shift)
        shared_loss = score(s, t, power, true)
        assert shared_loss == 2 * (6**power - length**power) ** 2
        assert score(s, t, power, private) == private_loss
        for weight in (Fraction(1, 17), Fraction(1, 2), Fraction(16, 17)):
            mixed = dict.fromkeys(true, weight) | dict.fromkeys(private, 1 - weight)
            assert score(s, t, power, mixed) > min(shared_loss, private_loss)
    for leg in (Fraction(13, 4), Fraction(7, 2), Fraction(7)):
        s, t, _, _ = distances(k, leg)
        assert score(s, t, power, true) == 0
        assert score(s, t, power, private) == private_loss
    return {
        "k": k,
        "power": power,
        "active_metric_points": len(points),
        "closed_metric_points": 3,
        "mixed_plan_checks": 3 * len(points),
        "threshold_lower": str(low),
        "threshold_upper": str(high),
        "private_loss_unnormalized": str(private_loss),
    }
