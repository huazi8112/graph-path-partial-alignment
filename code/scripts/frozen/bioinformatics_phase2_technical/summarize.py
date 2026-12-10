"""Summarize the sealed scores and a uniform-panel exposure calculation."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import mean  # noqa: E402
from typing import Any  # noqa: E402

RUN = _FROZEN.run_directory()
PHASE1 = RUN.parent / "bioinformatics_phase1_001"


def table(path: Path) -> list[dict[str, str]]:
    """Read the archived score table with strings preserved."""
    with _frozen_input(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def exposure(cases: list[dict[str, str]], pairs_per_panel: int) -> dict[str, Any]:
    """Expectation and union bound if panels were uniform subsets of each window."""
    per_window = [
        Fraction(
            pairs_per_panel * (int(r["longer"]) + int(r["newly_disconnected"])),
            int(r["total_pairs"]),
        )
        for r in cases
    ]
    expected_total = sum(per_window, Fraction())
    return {
        "windows": len(cases),
        "pairs_per_panel": pairs_per_panel,
        "expected_number_of_affected_pairs_across_panels": float(expected_total),
        "maximum_per_window_event_probability_upper_bound": float(max(per_window)),
        "probability_no_effect_anywhere_lower_bound": max(0.0, float(1 - expected_total)),
        "expectation_exact": str(expected_total),
    }


def summarize() -> None:
    """Build a reference-input-based exposure diagnostic and a method score summary."""
    all_saved = table(PHASE1 / "path_exposure_results.csv")
    nominal = [
        r for r in all_saved if r["variant"] == "nominal" and r["cohort"] == "nominal_endpoints"
    ]
    x50 = [r for r in nominal if r["axis"] == "x" and r["quantile"] == "0.5"]
    scores = table(RUN / "ablation_scores.csv")
    curve = table(RUN / "curve_scores.csv")
    fields = (
        "hard_worst_support_f1",
        "hard_worst_pair_f1",
        "numerical_support_f1",
        "numerical_pair_f1",
    )
    by_method = {}
    for arm in "ABCDEFGH":
        group = [r for r in scores if r["method"] == arm and r["status"] == "completed"]
        assert len(group) == 32
        by_method[arm] = {
            **{
                k: mean(float(r[k]) for r in group if r[k])
                for k in fields
                if any(r[k] for r in group)
            },
            "strict_witnesses": sum(
                r["reference_excluded_by_hard_witness"] == "True" for r in group
            ),
            "unique_soft_zero": sum(r["ref_is_unique_soft_zero"] == "True" for r in group),
            "numerical_zero": sum(r["numerical_loss"] == "0.0" for r in group),
        }
    summary = {
        "post_hoc_uniform_panel_reference": {
            "description": (
                "Probability bound for hypothetical uniform panels; " "no independence used."
            ),
            "six_endpoint_ablation": exposure(nominal, 15),
            "eight_endpoint_curve_source": exposure(x50, 28),
        },
        "method_scores": by_method,
        "windows_with_changed_source_endpoint_distances": sum(
            int(r["changed_distance_pairs"]) > 0 for r in scores if r["method"] == "A"
        ),
        "curve_steps_with_changed_source_endpoint_distances": sum(
            int(r["changed_distance_pairs"]) > 0 for r in curve
        ),
        "curve_relative_order": dict(Counter(r["ordering"] for r in curve)),
        "curve_steps_with_selected_plan_change": sum(
            float(r["normalised_joint_tv_from_x50"]) > 1e-10 for r in curve
        ),
    }
    with (RUN / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    summarize()
