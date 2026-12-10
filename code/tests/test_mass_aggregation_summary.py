"""Independent small references for missing-query denominators and tied ranks."""

import pytest

from paper2_alignment.mass_aggregation_summary import average_ranks, summarize_grid


def row(method: str, forward: list, reverse: list, atoms: int = 150) -> dict:
    """Construct one declared method row with its actual rejection penalty."""
    return {
        "atoms": atoms,
        "mass": 0.75,
        "method": method,
        "forward_errors": forward,
        "reverse_errors": reverse,
        "forward_all_reference_loss": sum(1 if x is None else x for x in forward) / len(forward),
    }


def test_common_queries_prevent_a_covered_only_ranking_reversal() -> None:
    records = [
        row("a", [0.1, 0.9, None], [0.2, None, 0.8]),
        row("b", [0.2, None, 0.05], [0.3, 0.4, None]),
    ]
    result = summarize_grid(records, ["a", "b"])
    assert result["settings"][0]["forward_reference_indices"] == [0]
    assert result["settings"][0]["bidirectional_reference_indices"] == [0]
    assert records[0]["common_forward_mean"] == 0.1
    assert records[1]["common_forward_mean"] == 0.2
    assert records[0]["common_bidirectional_mean"] == pytest.approx(0.15)
    assert records[0]["common_forward_mean_rank"] == 1
    assert records[1]["forward_all_reference_loss_rank"] == 1


def test_empty_global_common_set_is_undefined_and_not_a_zero_error() -> None:
    records = [
        row("a", [0.1, None], [0.2, None]),
        row("b", [0.3, None], [0.4, None]),
        row("a", [None, 0.1], [None, 0.2], 300),
        row("b", [None, 0.3], [None, 0.4], 300),
    ]
    result = summarize_grid(records, ["a", "b"])
    assert result["global_common_forward_indices"] == []
    assert all(r["global_common_forward_mean"] is None for r in records)


def test_failed_method_must_stay_and_blocks_setting_rankings() -> None:
    good = row("a", [0.1], [0.2])
    bad = {"atoms": 150, "mass": 0.75, "method": "b", "execution": "FAIL"}
    result = summarize_grid([good, bad], ["a", "b"])
    assert result["settings"][0]["complete"] is False
    assert "common_forward_mean_rank" not in good
    with pytest.raises(ValueError, match="Every declared"):
        summarize_grid([good], ["a", "b"])


def test_average_ranks_ties_and_tolerance_chain() -> None:
    assert average_ranks([4.0, 2.0, 2.0, 1.0]) == [4.0, 2.5, 2.5, 1.0]
    assert average_ranks([0.0, 0.75e-10, 1.5e-10]) == [1.5, 1.5, 3.0]
