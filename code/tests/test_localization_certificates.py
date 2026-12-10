"""Exact independent examples for the restored localization-certificate modules."""

from fractions import Fraction as F

import pytest

from paper2_alignment.landmark_uncertainty import paired_lower, reachable_atoms, sqrt_bounds
from paper2_alignment.sharp_landmark_uncertainty import actual_source_witness, target_minimum


def test_outward_square_root_encloses_irrational_value_exactly() -> None:
    lo, hi = sqrt_bounds(F(2), 48)
    assert lo * lo <= 2 <= hi * hi
    assert hi - lo == F(1, 1 << 48)
    assert sqrt_bounds(F(9, 16), 48) == (F(3, 4), F(3, 4))


def test_closed_cell_ties_differ_from_lowest_index_prediction_rule() -> None:
    sites = [(0, 0), (2, 0)]
    assert set(reachable_atoms(sites, (1, 0), 0)) == {0, 1}
    assert actual_source_witness(sites, (1, 0), 0, 0) == (F(0), F(0))
    assert actual_source_witness(sites, (1, 0), 1, 0) is None


def test_sharp_collinear_minimum_attains_triangle_inequality() -> None:
    # |p-0|-|p-2| is bounded below by -2, attained at p=0.
    lo, hi, point = target_minimum((F(0), F(0)), (F(2), F(0)), (F(1), F(0)), F(1), 48)
    assert lo <= -2 <= hi
    assert hi - lo <= F(1, 1 << 47)
    assert point == (F(0), F(0))


def test_identical_predictions_have_exact_zero_common_contrast() -> None:
    prediction = (F(3), F(4))
    _, common, squared = paired_lower(prediction, prediction, (F(0), F(0)), F(2), 48)
    assert common == squared == 0
    assert target_minimum(prediction, prediction, (F(0), F(0)), F(2), 48) == (
        F(0),
        F(0),
        (F(0), F(0)),
    )


def test_invalid_uncertainty_radius_is_rejected() -> None:
    with pytest.raises(ValueError):
        reachable_atoms([(0, 0)], (0, 0), -1)
    with pytest.raises(ValueError):
        target_minimum((F(0), F(0)), (F(1), F(1)), (F(0), F(0)), F(-1), 48)
