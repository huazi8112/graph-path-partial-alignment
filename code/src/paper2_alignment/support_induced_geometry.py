"""Exact small hard-matching reference with support-induced path metrics.

This research candidate is not the frozen LAC algorithm and is not a soft GW
global solver. Integer/rational inputs permit exact objectives and tie counts.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, permutations
from math import comb, factorial
from typing import Literal

Edge = tuple[int, int, Fraction]
Matrix = tuple[tuple[Fraction, ...], ...]
Mode = Literal["induced", "fixed", "expression"]


def path_metric(nodes: tuple[int, ...], edges: tuple[Edge, ...]) -> Matrix | None:
    """Return exact induced-subgraph shortest lengths, or None if disconnected.

    Undirected edge lengths must be positive. Missing edges are not assigned a
    finite penalty. Nodes are returned in the supplied order; duplicates raise.
    """
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("Provide a nonempty set of distinct node indices")
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    distances: list[list[Fraction | None]] = [[None] * n for _ in nodes]
    for i in range(n):
        distances[i][i] = Fraction(0)
    for u, v, weight in edges:
        if u == v or weight <= 0:
            raise ValueError("Positive, non-self undirected edges are required")
        if u in index and v in index:
            i, j = index[u], index[v]
            prior = distances[i][j]
            if prior is None or weight < prior:
                distances[i][j] = distances[j][i] = weight
    for k in range(n):
        for i in range(n):
            for j in range(n):
                left, right, old = distances[i][k], distances[k][j], distances[i][j]
                if left is not None and right is not None:
                    value = left + right
                    if old is None or value < old:
                        distances[i][j] = value
    if any(value is None for row in distances for value in row):
        return None
    return tuple(tuple(value for value in row if value is not None) for row in distances)


def enumerate_objectives(
    n_source: int,
    n_target: int,
    source_edges: tuple[Edge, ...],
    target_edges: tuple[Edge, ...],
    expression: Matrix,
    q: int,
    geometry_weight: Fraction,
) -> list[tuple[tuple[tuple[int, int], ...], dict[str, Fraction]]]:
    """Enumerate all connected-support q-matchings under three fixed objectives.

    All methods use identical support feasibility and atom budget. The induced
    candidate recomputes path metrics on selected vertices; the fixed comparator
    restricts the full-graph path matrices. Expression is a pre-specified n by m
    nonnegative cost matrix. Return every plan with exact rational objective.
    Raises ValueError for invalid dimensions, disconnected full inputs, or an
    empty feasible domain. Complexity is combinatorial; this is a reference only.
    """
    if not 1 <= q <= min(n_source, n_target) or geometry_weight < 0:
        raise ValueError("Invalid cardinality or negative geometry weight")
    if comb(n_source, q) * comb(n_target, q) * factorial(q) > 100000:
        raise ValueError("Exact reference is limited to 100000 possible hard candidates")
    if len(expression) != n_source or any(len(r) != n_target for r in expression):
        raise ValueError("Expression shape must equal source by target node count")
    if any(value < 0 for row in expression for value in row):
        raise ValueError("Expression costs must be nonnegative")
    for n, edges in ((n_source, source_edges), (n_target, target_edges)):
        if any(u < 0 or v < 0 or u >= n or v >= n for u, v, _ in edges):
            raise ValueError("Edge node outside the input graph")
    full_x = path_metric(tuple(range(n_source)), source_edges)
    full_y = path_metric(tuple(range(n_target)), target_edges)
    if full_x is None or full_y is None:
        raise ValueError("Reference inputs must be connected as full graphs")
    source_metrics = {
        s: d
        for s in combinations(range(n_source), q)
        if (d := path_metric(s, source_edges)) is not None
    }
    target_metrics = {
        t: d
        for t in combinations(range(n_target), q)
        if (d := path_metric(t, target_edges)) is not None
    }
    rows = []
    for s, dx in source_metrics.items():
        for t, dy in target_metrics.items():
            for ordering in permutations(range(q)):
                matched = tuple(t[j] for j in ordering)
                unary = sum((expression[i][j] for i, j in zip(s, matched)), Fraction(0)) / q
                induced = sum(
                    (
                        (dx[i][k] - dy[ordering[i]][ordering[k]]) ** 2
                        for i in range(q)
                        for k in range(q)
                    ),
                    Fraction(0),
                ) / (q * q)
                fixed = sum(
                    (
                        (full_x[s[i]][s[k]] - full_y[matched[i]][matched[k]]) ** 2
                        for i in range(q)
                        for k in range(q)
                    ),
                    Fraction(0),
                ) / (q * q)
                rows.append(
                    (
                        tuple(zip(s, matched)),
                        {
                            "expression": unary,
                            "induced": unary + geometry_weight * induced,
                            "fixed": unary + geometry_weight * fixed,
                        },
                    )
                )
    if not rows:
        raise ValueError("No connected-support matching at the specified cardinality")
    return rows
