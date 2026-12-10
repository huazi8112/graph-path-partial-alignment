"""Exact finite checks for the sparse-shortcut objective separation."""

from __future__ import annotations

from itertools import combinations, permutations, product
from math import comb, perm

Edge = tuple[int, int]
Matrix = list[list[int]]
Loss = tuple[int, int, int, int]


def shortest_paths(graph: Matrix) -> Matrix:
    """Return all-pairs shortest paths on a complete positive weighted graph."""
    distance = [row.copy() for row in graph]
    for h, i, j in product(range(len(distance)), repeat=3):
        distance[i][j] = min(distance[i][j], distance[i][h] + distance[h][j])
    return distance


def construct(k: int) -> tuple[Matrix, Matrix, Matrix, int]:
    """Return source, target, intrinsic distances, and their common length scale."""
    pairs = list(combinations(range(k), 2))
    tick = 48000 * (k - 1) * (10 * len(pairs)) ** 2
    spacing = tick // (10 * len(pairs))
    shared = [[0] * k for _ in range(k)]
    source = [[0 if i == j else 7 * tick for j in range(2 * k + 1)] for i in range(2 * k + 1)]
    target = [[0 if i == j else 8 * tick for j in range(2 * k)] for i in range(2 * k)]
    for rank, (i, j) in enumerate(pairs):
        shared[i][j] = shared[j][i] = 6 * tick + rank * spacing
        source[i][j] = source[j][i] = target[i][j] = target[j][i] = shared[i][j]
        source[k + i][k + j] = source[k + j][k + i] = 5 * tick + rank * spacing
        target[k + i][k + j] = target[k + j][k + i] = source[k + i][k + j] + 1
    for i in (0, 1):
        source[2 * k][i] = source[i][2 * k] = 2 * tick
    assert shortest_paths([row[:k] for row in source[:k]]) == shortest_paths(shared)
    assert shortest_paths([row[:k] for row in target[:k]]) == shortest_paths(shared)
    return shortest_paths(source), shortest_paths(target), shortest_paths(shared), tick


def score(values: list[int], units: int) -> Loss:
    """Return squared, binary, absolute and maximum objective numerators."""
    return sum(v * v for v in values), sum(2 * v > units for v in values), sum(values), max(values)


def check_hard(
    k: int,
    power: int,
    tick: int,
    sx: Matrix,
    sy: Matrix,
    true: tuple[Edge, ...],
    q: tuple[Edge, ...],
) -> dict[str, int]:
    """Independently enumerate all fixed-cardinality hard partial matchings."""
    units = tick ** (power - 1)
    positions = tuple(combinations(range(k), 2))
    minima: list[int | None] = [None] * 4
    winners: list[list[tuple[Edge, ...]]] = [[] for _ in minima]
    count_other: int | None = None
    for rows in combinations(range(len(sx)), k):
        for cols in permutations(range(len(sy)), k):
            plan = tuple(zip(rows, cols))
            residuals = [abs(sx[rows[i]][rows[j]] - sy[cols[i]][cols[j]]) for i, j in positions]
            scores = score(residuals, units)
            for ix, value in enumerate(scores):
                previous = minima[ix]
                if previous is None or value < previous:
                    minima[ix], winners[ix] = value, [plan]
                elif value == previous:
                    winners[ix].append(plan)
            if plan != true and (count_other is None or scores[1] < count_other):
                count_other = scores[1]
    assert winners[0] == [q] and winners[1] == [true]
    assert minima[1] == 1 and count_other == k - 1
    assert true not in winners[2] and true not in winners[3]
    return {
        "hard_plans": comb(len(sx), k) * perm(len(sy), k),
        "second_consensus_count": count_other,
        "squared_winners": len(winners[0]),
        "consensus_winners": len(winners[1]),
    }


def verify(k: int, power: int) -> dict[str, int]:
    """Check all loss coefficients and selected fractional feasible plans."""
    source, target, intrinsic, tick = construct(k)
    assert [(i, j) for i, j in combinations(range(k), 2) if source[i][j] != target[i][j]] == [
        (0, 1)
    ]
    assert (
        sum(
            all(
                intrinsic[i][j] == intrinsic[order[i]][order[j]]
                for i, j in combinations(range(k), 2)
            )
            for order in permutations(range(k))
        )
        == 1
    )
    sx = [[v**power for v in row] for row in source]
    sy = [[v**power for v in row] for row in target]
    true = tuple((i, i) for i in range(k))
    q = tuple((i, i) for i in range(k, 2 * k))
    edges = tuple(product(range(len(sx)), range(len(sy))))
    degree = dict.fromkeys(edges, 0)
    units = tick ** (power - 1)
    for e, f in combinations(edges, 2):
        residual = abs(sx[e[0]][f[0]] - sy[e[1]][f[1]])
        assert residual == 0 or residual >= units
        if residual == 0:
            assert (e in true) == (f in true)
            degree[e] += 1
            degree[f] += 1
    assert max(degree[e] for e in edges if e not in true) == 1

    denominator = tick ** (2 * power)
    margin_denominator = 4 * k * (10 * comb(k, 2)) ** 2
    q_value = sum((sx[e[0]][f[0]] - sy[e[1]][f[1]]) ** 2 for e, f in product(q, repeat=2))
    assert q_value > 0
    swapped = ((0, 2), (2, 0), *true[3:], (1, k))
    for left, right in ((true, q), (q, swapped), (true, swapped)):
        for weight in range(18):
            plan = dict.fromkeys(left, 17 - weight)
            for e in right:
                plan[e] = plan.get(e, 0) + weight
            assert sum(plan.values()) == 17 * k
            assert all(
                sum(v for e, v in plan.items() if e[axis] == j) <= 17
                for axis, size in enumerate((len(sx), len(sy)))
                for j in range(size)
            )
            squared = binary = 0
            for (e, xe), (f, xf) in product(plan.items(), repeat=2):
                residual = abs(sx[e[0]][f[0]] - sy[e[1]][f[1]])
                squared += residual**2 * xe * xf
                binary += (2 * residual > units) * xe * xf
            outside_q = sum(v for e, v in plan.items() if e not in q)
            assert (
                squared - 17**2 * q_value
            ) * margin_denominator >= outside_q * 17 * k * denominator
            outside_true = sum(v for e, v in plan.items() if e not in true)
            binary_bound = outside_true * (17 * (2 * k - 2) - outside_true)
            binary_bound += 34 * max(0, 17 - outside_true)
            assert binary >= binary_bound
    result = {
        "k": k,
        "power": power,
        "unordered_edge_pairs": comb(len(edges), 2),
        "soft_checks": 54,
    }
    if k <= 4:
        result.update(check_hard(k, power, tick, sx, sy, true, q))
    return result
