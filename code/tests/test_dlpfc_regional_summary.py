"""Hand-scored four-endpoint regional fractions, orientation and normalized TV."""

from __future__ import annotations

import numpy as np
import pytest

from summarize_dlpfc_regional_scores import contrast_row, normalized_plan_tv


def record(n: int, same: float, moved: float, full: float) -> dict[str, str]:
    """Encode independently hand-scored masses using the public producer schema."""
    return {
        "qualified_endpoint_count": str(n),
        "same_mass": str(same),
        "moved_mass": str(moved),
        "full_same_mass": str(full),
        "same_per_fixed_capacity": str(same / (n / 4)) if n else "",
        "coverage_per_fixed_capacity": str(moved / (n / 4)) if n else "",
    }


def test_directional_fixed_capacity_and_plan_tv_match_hand_calculation() -> None:
    # Labels A/B/C/D on both sides. Swapping the first two of three0.25 edges
    # preserves mass0.75; the source exposed set is{0,2}, target exposed set{0}.
    pp = np.diag([0.25, 0.25, 0.25, 0.0])
    ss = pp.copy()
    ss[0, 0] = ss[1, 1] = 0
    ss[0, 1] = ss[1, 0] = 0.25
    tv = normalized_plan_tv(pp, ss)
    assert tv == pytest.approx(2 / 3)
    source = {
        "P/P": record(2, 0.5, 0.5, 0.75),
        "S/P": record(2, 0.5, 0.5, 0.75),
        "S/S": record(2, 0.25, 0.5, 0.25),
    }
    target = {
        "P/P": record(1, 0.25, 0.25, 0.75),
        "S/P": record(1, 0.25, 0.25, 0.75),
        "S/S": record(1, 0, 0.25, 0.25),
    }
    forward = contrast_row("tiny", "source_to_target", source, 4, tv)
    backward = contrast_row("tiny", "target_to_source", target, 4, tv)
    assert forward["same_pp"] == backward["same_pp"] == 1
    assert forward["same_ss"] == 0.5
    assert backward["same_ss"] == 0
    assert forward["delta_same_ss_minus_pp"] == -0.5
    assert backward["delta_same_ss_minus_pp"] == -1
    assert forward["coverage_pp"] == forward["coverage_ss"] == 1
    assert forward["full_same_ss_of_mass"] == pytest.approx(1 / 3)
    assert backward["normalized_plan_tv_pp_ss"] == forward["normalized_plan_tv_pp_ss"]


def test_empty_exposure_stays_undefined_and_inconsistent_fractions_fail() -> None:
    empty = {arm: record(0, 0, 0, 0.75) for arm in ("P/P", "S/P", "S/S")}
    row = contrast_row("tiny", "source_to_target", empty, 4, 0)
    assert row["same_pp"] is row["coverage_ss"] is row["delta_same_ss_minus_pp"] is None
    assert row["full_same_pp_of_mass"] == 1
    empty["S/S"]["qualified_endpoint_count"] = "1"
    with pytest.raises(ValueError, match="fixed exposed population"):
        contrast_row("tiny", "source_to_target", empty, 4, 0)
    wrong = {arm: record(2, 0.5, 0.5, 0.75) for arm in ("P/P", "S/P", "S/S")}
    wrong["S/S"]["same_per_fixed_capacity"] = "0.5"
    with pytest.raises(ValueError, match="normalized regional"):
        contrast_row("tiny", "source_to_target", wrong, 4, 0)
