"""Independent tiny finite examples for zero-loss and strict-exclusion certificates."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from paper2_alignment.bilateral_soft_certificates import certify_domain
from paper2_alignment.workflow_certificate_primitives import independent_vertices


@pytest.mark.parametrize("positions,ties", [([0.0, 1.0, 3.0], 1), ([0.0, 1.0, 2.0], 2)])
def test_nonnegative_zero_certificate_distinguishes_unique_and_symmetric_optima(
    positions: list[float], ties: int
) -> None:
    xy = np.asarray(positions)
    distances = np.abs(xy[:, None] - xy[None, :])
    edges = np.asarray(
        [[3 * i + j for i, j in enumerate(p)] for p in permutations(range(3))], dtype=np.int64
    )
    result = certify_domain(distances, distances, edges, [0, 4, 8])
    assert result["hard_reference_ties"] == ties
    assert result["reference_exact"] == "0"
    assert result["status"] == (
        "certified_unique_soft" if ties == 1 else "certified_nonunique_soft"
    )


def test_a_wrong_reference_has_a_feasible_exact_hard_witness() -> None:
    xy = np.asarray([0.0, 1.0, 3.0])
    distances = np.abs(xy[:, None] - xy[None, :])
    edges = np.asarray(
        [[3 * i + j for i, j in enumerate(p)] for p in permutations(range(3))], dtype=np.int64
    )
    result = certify_domain(distances, distances, edges, [1, 3, 8])
    assert result["status"] == "disproven_hard"
    assert result["witness_plan"] == [0, 4, 8]


def test_missing_reference_fails_before_certifying() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        certify_domain(np.zeros((2, 2)), np.zeros((2, 2)), np.asarray([[0, 3]]), [1, 2])


def test_eight_node_pair_and_kernel_normalizations_agree_exactly() -> None:
    xy = np.arange(8, dtype=np.float64) / 2
    distance = np.abs(xy[:, None] - xy[None, :])
    result = certify_domain(distance, distance, independent_vertices(), [0, 9, 18, 27])
    assert result["status"] == "certified_nonunique_soft"
    assert result["reference_exact"] == "0"
    assert result["vertices"] == 117600
