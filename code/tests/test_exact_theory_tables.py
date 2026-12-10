"""Independent small exact references for the finite-table production chain."""

from __future__ import annotations

import copy
from fractions import Fraction
from itertools import combinations, permutations, product

import pytest

from paper2_alignment import exact_complete_rejection as complete
from paper2_alignment import exact_sparse_shortcut as shortcut
from paper2_alignment import exact_support_transition as transition
from paper2_alignment.exact_theory_tables import (
    FINITE_CHECK_SPEC,
    scientific,
    switch_scales,
    validate_spec,
)


def test_complete_boundary_integer_enumerator_matches_fraction_reference() -> None:
    """Score all 120 k=2 plans directly in normalized rational arithmetic."""
    source, target = complete.graph_cost(2, 2, True), complete.graph_cost(2, 2, False)
    values = {}
    for rows in combinations(range(5), 2):
        for columns in permutations(range(4), 2):
            edges = tuple(zip(rows, columns))
            values[edges] = (
                sum(
                    (
                        (source[i][a] - target[j][b]) ** 2
                        for (i, j), (a, b) in product(edges, repeat=2)
                    ),
                    Fraction(0),
                )
                / 4
            )
    minimum = min(values.values())
    expected_winners = {p for p, value in values.items() if value == minimum}
    actual, winners = complete.hard_minimum(source, target, 2)
    assert len(values) == 120
    assert actual == minimum == Fraction(1, 20000)
    assert set(winners) == expected_winners == {((2, 2), (3, 3)), ((2, 3), (3, 2))}


def test_shortcut_distances_match_simple_path_enumeration() -> None:
    """Independently enumerate simple paths on a small weighted complete graph."""
    graph = [[0, 9, 2, 20], [9, 0, 4, 3], [2, 4, 0, 12], [20, 3, 12, 0]]
    expected = [[0] * 4 for _ in range(4)]
    for source in range(4):
        for target in range(4):
            if source == target:
                continue
            other = set(range(4)) - {source, target}
            paths = []
            for n in range(len(other) + 1):
                for middle in permutations(other, n):
                    nodes = (source, *middle, target)
                    paths.append(sum(graph[a][b] for a, b in zip(nodes, nodes[1:])))
            expected[source][target] = min(paths)
    assert shortcut.shortest_paths(graph) == expected


def test_switch_s5_scales_follow_exact_bracket_and_persistence_formula() -> None:
    """Use the separately constructed private rank offsets to check U and rho."""
    record = transition.check_case(3, 1)
    row = switch_scales(record)
    shift = Fraction(1, 86400000)
    energy = 3 * shift**2
    assert Fraction(row["U_p_exact"]) == energy
    assert Fraction(row["bracket_width_exact"]) == Fraction(1, 2**63)
    assert Fraction(row["rho_cross_exact"]) == energy / 6
    low = Fraction(row["critical_shortening_lower_exact"])
    high = Fraction(row["critical_shortening_upper_exact"])
    assert low**2 <= energy < high**2
    assert row["critical_shortening_display"] == "2.00e-8"
    assert row["rho_cross_display"] == "6.70e-17"
    assert row["bracket_width_display"] == "1.084e-19"


def test_finite_check_protocol_rejects_dropped_cases_or_changed_budget() -> None:
    """A subset or reduced threshold budget cannot masquerade as both full tables."""
    validate_spec(FINITE_CHECK_SPEC)
    for family, key, value in (
        ("complete_rejection", "k", [3]),
        ("support_transition", "bisection_steps", 32),
    ):
        changed = copy.deepcopy(FINITE_CHECK_SPEC)
        changed[family][key] = value
        with pytest.raises(ValueError, match="full finite-check protocol"):
            validate_spec(changed)
    assert scientific(Fraction(1, 2**63), 4) == "1.084e-19"
