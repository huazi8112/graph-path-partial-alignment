"""Independent exact consequences of the published representative construction."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import numpy as np

from paper2_alignment.theory_figure_data import build_theory_data


def test_complete_loss_has_the_unique_private_floor_triangle() -> None:
    """Enumerate every possible triangle; do not select only the expected support."""
    _, arrays, _, exact = build_theory_data()
    loss = arrays["K"]
    adjacency = loss == float(Fraction(1, 90000))
    triangles = [
        (i, j, k)
        for i, j, k in combinations(range(42), 3)
        if adjacency[i, j] and adjacency[i, k] and adjacency[j, k]
    ]
    assert triangles == [(3, 4, 5)]
    assert exact["isolate_count"] == 33
    assert exact["loss_R_exact"] == "4969/3240"
    assert exact["loss_Q_exact"] == "1/135000"


def test_distinct_switch_family_is_analytic_and_bracketed() -> None:
    """Check both hard endpoints, threshold and curvature without saved plot inputs."""
    _, arrays, curves, exact = build_theory_data()
    case = exact["threshold_case"]
    energy = Fraction(case["U_p"])
    low, high = Fraction(case["threshold_lower"]), Fraction(case["threshold_upper"])
    assert energy == Fraction(1, 2488320000000000)
    assert (6 - low) ** 2 > energy >= (6 - high) ** 2
    assert high - low <= Fraction(1, 2**63)
    np.testing.assert_array_equal(curves["minimum"][:, 1], np.minimum(curves["R"][:, 1], 1))
    assert curves["R"][100, 1] == curves["Q"][100, 1] == 1
    for name in ("coupling_R", "coupling_Q"):
        assert arrays[name].sum() == 3
        assert max(arrays[name].sum(axis=0)) == max(arrays[name].sum(axis=1)) == 1
