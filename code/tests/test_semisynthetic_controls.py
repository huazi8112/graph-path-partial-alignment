"""Independent small checks of construction truth, noise and abstention accounting."""

from fractions import Fraction

import numpy as np
import pytest

from paper2_alignment.semisynthetic_controls import (
    endpoint_views,
    multinomial_frame,
    receiver_scores,
)
from verify_controlled_hard_witnesses import exact_gap, hard_pairs


def test_overlap_is_exact_and_private_candidates_are_disjoint() -> None:
    source = np.array([1] * 20 + [0] * 10, dtype=bool)
    target = np.array([0] * 10 + [1] * 20, dtype=bool)
    x, y = endpoint_views(source, target, 12, 0.5, 17)
    assert len(set(x) & set(y)) == 6
    assert len(set(x)) == len(set(y)) == 12
    assert source[x].all() and target[y].all()
    assert not np.array_equal(x[:6], y[:6])


def test_multinomial_draws_preserve_libraries_and_independent_sides() -> None:
    counts = np.tile(np.array([100.0, 60.0, 40.0, 10.0]), (16, 1))
    left = multinomial_frame(counts, 2.0, 71)
    right = multinomial_frame(counts, 2.0, 72)
    np.testing.assert_array_equal(left.sum(1), counts.sum(1))
    assert not np.array_equal(left, right)
    np.testing.assert_array_equal(left, multinomial_frame(counts, 2.0, 71))


def test_rejection_loss_retains_an_uncovered_known_receiver() -> None:
    ids = np.array([1, 2, 3], dtype=np.int64)
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    plan = np.diag([1 / 3, 1 / 3, 0.0])
    score = receiver_scores(plan, ids, ids, xy, xy)
    assert score["identity_mass"] == pytest.approx(1.0)
    assert score["target_rejection_loss"] == pytest.approx(1 / 3)
    assert score["source_rejection_loss"] == pytest.approx(1 / 3)


def test_invalid_fractional_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="integer counts"):
        multinomial_frame(np.array([[0.5, 1.0]]), 0.1, 3)


def test_ordered_pair_exact_witness_normalization() -> None:
    """Two off-diagonal .25 residuals versus two unit residuals give gap 3/8."""
    matrices = [np.array([[0.0, d], [d, 0.0]]) for d in (1, 1.5, 2, 3)]
    hard, reference, gap = exact_gap(matrices)
    assert hard == Fraction(1, 8)
    assert reference == Fraction(1, 2)
    assert gap == Fraction(3, 8)


def test_hard_decode_preserves_exact_partial_cardinality() -> None:
    """The zero third row does not force a full assignment of three true edges."""
    plan = np.diag([1 / 3, 1 / 3, 0.0])
    rows, cols = hard_pairs(plan, 2)
    assert len(rows) == len(set(rows)) == len(set(cols)) == 2
    assert set(zip(rows, cols)) == {(0, 0), (1, 1)}
