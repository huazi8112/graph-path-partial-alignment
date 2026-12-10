"""Try an exact sufficient continuous-domain certificate on the saved pure structure costs."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))


from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
from fractions import Fraction  # noqa: E402
from typing import Any  # noqa: E402

import fit_cases as fit  # noqa: E402
import numpy as np  # noqa: E402
from prepare_panels import RUN  # noqa: E402
from run_panels import json_read, panel_arrays, validate_seal  # noqa: E402

MAX_EXACT_FALLBACKS = 256


def audit(case: str) -> dict[str, Any]:
    """Lower-bound the squared-distortion bilinear form at all pairs of hard vertices.

    A feasible soft plan is a convex combination of the mass-four hard plans.
    The square objective is the corresponding double mixture of these cross terms.
    If every cross term is at least the reference value, a unique hard minimizer
    remains the unique soft minimizer because of its competitors' diagonal terms.
    A cross term below the reference defeats this sufficient certificate only.
    """
    data = panel_arrays(case)
    x, y = data["ambient_x"], data["target"]
    reference = tuple(sorted(map(tuple, json_read(f"reference/{case}.json")["reference"])))
    matchings = fit.hard_plans(6, 6, 4)
    indices = np.asarray(matchings, dtype=np.int64)
    edges = indices[..., 0] * 6 + indices[..., 1]
    (dx, dy), d = fit.integerize([x, y])
    kernel = ((dx[:, None, :, None] - dy[None, :, None, :]) ** 2).reshape(36, 36)
    potentials = kernel[edges, :].sum(axis=1)
    ref_i = matchings.index(reference)
    reference_value = potentials[ref_i, edges[ref_i]].sum()
    diagonal = potentials[np.arange(len(edges))[:, None], edges].sum(axis=1)
    if np.count_nonzero(diagonal == reference_value) != 1 or np.any(diagonal < reference_value):
        raise ValueError("Reference is not the unique hard optimum.")
    by_source_target = potentials.reshape(len(edges), 6, 6)
    row_floor = np.sort(by_source_target.min(axis=2), axis=1)[:, :4].sum(axis=1)
    col_floor = np.sort(by_source_target.min(axis=1), axis=1)[:, :4].sum(axis=1)
    ambiguous = np.flatnonzero(np.maximum(row_floor, col_floor) < reference_value)
    exact_calls = 0
    status = "certified_unique_global"
    found_cross_gap = None
    for idx in ambiguous[:MAX_EXACT_FALLBACKS]:
        total = min(potentials[idx, edges].sum(axis=1))
        exact_calls += 1
        if total < reference_value:
            status = "certificate_inconclusive_cross_term"
            found_cross_gap = str(Fraction(total - reference_value, 16 * d**2))
            break
    if status == "certified_unique_global" and exact_calls < len(ambiguous):
        status = "certificate_inconclusive_budget"
    return dict(
        case=case,
        certificate_status=status,
        hard_reference_loss=str(Fraction(reference_value, 16 * d**2)),
        first_relaxation_inconclusive_vertices=len(ambiguous),
        exact_fallback_vertices=exact_calls,
        first_negative_bilinear_gap_exact=found_cross_gap,
    )


def main() -> None:
    """Recheck seals, then apply the certificate without changing any transport plan."""
    for seal in ("input_seal.json", "core_seal.json", "native_seal.json"):
        validate_seal(seal, allow_reference=True)
    results = [
        audit(r["case"])
        for r in json_read("inputs.json")
        if r["status"] == "finite" and r["kind"] == "ablation"
    ]
    with (RUN / "bilinear_audit.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
