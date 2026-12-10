"""Verify finite instances of the graph construction with rational arithmetic."""

from __future__ import annotations

from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import isqrt

Matrix = list[list[Q]]
Edge = tuple[int, int]
Interval = tuple[Q, Q]
RADIX = 10**10


def root_interval(value: Q, power: int) -> Interval:
    """Enclose the raw graph length associated with a ground-cost entry."""
    if power == 1:
        return value, value
    floor = isqrt((value.numerator * RADIX**2) // value.denominator)
    lower, upper = Q(floor, RADIX), Q(floor + 1, RADIX)
    if lower**2 == value:
        return lower, lower
    assert lower**2 < value < upper**2
    return lower, upper


def shortest_paths(lengths: Matrix) -> Matrix:
    """Compute rational all-pairs shortest paths on a complete graph."""
    distance = [row.copy() for row in lengths]
    for h, i, j in product(range(len(distance)), repeat=3):
        distance[i][j] = min(distance[i][j], distance[i][h] + distance[h][j])
    return distance


def graph_cost(k: int, power: int, source: bool) -> Matrix:
    """Construct analytic graph lengths and recover costs from shortest paths."""
    n = 2 * k + int(source)
    pairs = list(combinations(range(k), 2))
    rank = {pair: order for order, pair in enumerate(pairs)}
    delta = Q(1, 100 * len(pairs))
    direct = [[Q(0) for _ in range(n)] for _ in range(n)]
    costs = [row.copy() for row in direct]
    for i, j in combinations(range(n), 2):
        if j < k:
            length = Q(7, 2) + Q(rank[i, j], 20 * len(pairs))
        elif j == 2 * k:
            length = Q(1) if i < k else Q(5, 2)
        else:
            length = Q(5, 2) if source else Q(4)
        value = length**power
        if k <= i < j < 2 * k:
            value = Q(3**power) + delta * (4 * rank[i - k, j - k] + int(not source))
        direct[i][j] = direct[j][i] = value
        if source and j < k:
            value = Q(2**power)
        costs[i][j] = costs[j][i] = value

    lower, upper = [row.copy() for row in direct], [row.copy() for row in direct]
    for i, j in combinations(range(n), 2):
        low, high = root_interval(direct[i][j], power)
        lower[i][j] = lower[j][i] = low
        upper[i][j] = upper[j][i] = high
    short_lower, short_upper = shortest_paths(lower), shortest_paths(upper)
    for i, j in combinations(range(n), 2):
        expected_low, expected_high = root_interval(costs[i][j], power)
        assert (short_lower[i][j], short_upper[i][j]) == (expected_low, expected_high)

    shared = [row[:k] for row in lower[:k]]
    assert shortest_paths(shared) == shared
    assert len({shared[i][j] for i, j in pairs}) == len(pairs)
    no_hub = shortest_paths([row[: 2 * k] for row in lower[: 2 * k]])
    assert [row[:k] for row in no_hub[:k]] == shared
    return costs


def loss(source: Matrix, target: Matrix, left: Edge, right: Edge) -> Q:
    """Return one ordered GW loss coefficient."""
    i, j = left
    a, b = right
    return (source[i][a] - target[j][b]) ** 2


def hard_minimum(source: Matrix, target: Matrix, k: int) -> tuple[Q, list[tuple[Edge, ...]]]:
    """Enumerate every hard plan using precomputed integer ground costs."""
    from math import lcm

    denominator = lcm(
        *(entry.denominator for matrix in (source, target) for row in matrix for entry in row)
    )
    sx = [[int(value * denominator) for value in row] for row in source]
    sy = [[int(value * denominator) for value in row] for row in target]
    best: int | None = None
    winners: list[tuple[Edge, ...]] = []
    positions = list(combinations(range(k), 2))
    for rows in combinations(range(len(source)), k):
        for columns in permutations(range(len(target)), k):
            score = sum(
                (sx[rows[i]][rows[j]] - sy[columns[i]][columns[j]]) ** 2 for i, j in positions
            )
            plan = tuple(zip(rows, columns))
            if best is None or score < best:
                best, winners = score, [plan]
            elif score == best:
                winners.append(plan)
    assert best is not None
    return Q(2 * best, (denominator * k) ** 2), winners


def verify_case(k: int, power: int) -> dict[str, int | str | None]:
    """Check the residual-floor certificate and selected negative controls."""
    source, target = graph_cost(k, power, True), graph_cost(k, power, False)
    edges = list(product(range(len(source)), range(len(target))))
    optimum = tuple((k + i, k + i) for i in range(k))
    shared = tuple((i, i) for i in range(k))
    floor = Q(1, 100 * (k * (k - 1) // 2)) ** 2
    next_loss = min(
        coefficient
        for e, f in combinations(edges, 2)
        if (coefficient := loss(source, target, e, f)) > floor
    )
    assert next_loss >= 9 * floor
    degrees = dict.fromkeys(edges, 0)
    for e, f in combinations(edges, 2):
        coefficient = loss(source, target, e, f)
        assert coefficient >= floor
        if min(*e, *f) < k or max(*e, *f) >= 2 * k:
            assert coefficient >= Q(4, 25)
        if coefficient == floor:
            degrees[e] += 1
            degrees[f] += 1
    assert all(degrees[e] == k - 1 for e in optimum)
    max_degree_outside = max(degrees[e] for e in edges if e not in optimum)
    assert max_degree_outside == 1
    best = floor * (1 - Q(1, k))
    margin = 8 * floor * (1 - Q(2, k))
    assert all(loss(source, target, e, e) == 0 for e in edges)
    assert all(loss(source, target, e, f) == floor for e, f in combinations(optimum, 2))
    assert all(loss(source, target, e, f) > floor for e, f in combinations(shared, 2))
    for fraction in (Q(0), Q(1, 17), Q(1, 2), Q(16, 17), Q(1)):
        plan = {**dict.fromkeys(optimum, 1 - fraction), **dict.fromkeys(shared, fraction)}
        score = sum(
            loss(source, target, e, f) * x * y for e, x in plan.items() for f, y in plan.items()
        )
        assert score / k**2 - best >= margin * fraction
        if k >= 3:
            assert score / k**2 - best >= fraction / 10
    hard_minimizers = None
    enumerated_hard_plans = None
    if k <= 3:
        enumerated_best, winners = hard_minimum(source, target, k)
        assert enumerated_best == best
        expected = [optimum]
        if k == 2:
            expected.append(((k, k + 1), (k + 1, k)))
        assert set(winners) == set(expected)
        hard_minimizers = len(winners)
        enumerated_hard_plans = len(list(combinations(range(len(source)), k))) * len(
            list(permutations(range(len(target)), k))
        )
    return {
        "k": k,
        "distance_power": power,
        "ordered_coefficients_covered_by_symmetry": len(edges) ** 2,
        "distinct_unordered_edge_pairs_checked": len(edges) * (len(edges) - 1) // 2,
        "max_floor_degree_outside_q": max_degree_outside,
        "min_above_floor": str(next_loss),
        "loss_at_q": str(best),
        "margin": str(margin),
        "enumerated_hard_plans": enumerated_hard_plans,
        "enumerated_hard_minimizers": hard_minimizers,
    }
