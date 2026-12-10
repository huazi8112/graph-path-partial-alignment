"""Check the designated plan's exact directional derivative on all hard vertices."""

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
from prepare_panels import RUN  # noqa: E402
from run_panels import json_read, panel_arrays, validate_seal  # noqa: E402
from score_cases import exact  # noqa: E402


def audit(case: str) -> dict[str, Any]:
    """Minimize the exact linear tangent over the mass-four matching polytope."""
    data = panel_arrays(case)
    x, y = data["ambient_x"], data["target"]
    refs = json_read(f"reference/{case}.json")
    reference = tuple(sorted(map(tuple, refs["reference"])))
    candidates = fit.hard_plans(6, 6, 4)
    dxdy, d = fit.integerize([x, y])
    dx, dy = dxdy
    potentials = sum((dx[:, i, None] - dy[None, :, j]) ** 2 for i, j in reference)
    score_denominator = d**2 * 4**2
    reference_loss = exact(x, y, None, reference, "A")
    reference_cross = Fraction(sum(potentials[i, j] for i, j in reference), score_denominator)
    if reference_cross != reference_loss:
        raise ValueError("Tangent kernel normalization mismatch.")
    scores = (
        (sum(potentials[i, j] for i, j in candidate), idx)
        for idx, candidate in enumerate(candidates)
        if candidate != reference
    )
    value, index = min(scores)
    plan = candidates[index]
    b = Fraction(value, score_denominator)
    slope = 2 * (b - reference_loss)
    epsilon, improvement = None, None
    if slope < 0:
        curvature = exact(x, y, None, plan, "A") + reference_loss - 2 * b
        epsilon = min(Fraction(1), -slope / (2 * curvature)) if curvature > 0 else Fraction(1)
        improvement = -(slope * epsilon + curvature * epsilon**2)
        if not 0 < epsilon <= 1 or improvement <= 0:
            raise ValueError("Computed mixture is not a strict feasible witness.")
    return {
        "case": case,
        "exact_min_slope_other_vertices": str(slope),
        "float_min_slope_other_vertices": float(slope),
        "stationarity": (
            "strict_local_min" if slope > 0 else "descent" if slope < 0 else "tangent_tie"
        ),
        "mixture_coefficient": str(epsilon) if epsilon is not None else None,
        "strict_gain_exact": str(improvement) if improvement is not None else None,
        "direction_plan": plan,
    }


def main() -> None:
    """Run only after the primary exact and numerical predictions have been sealed."""
    validate_seal("input_seal.json", allow_reference=True)
    validate_seal("core_seal.json", allow_reference=True)
    validate_seal("native_seal.json", allow_reference=True)
    values = [
        audit(r["case"])
        for r in json_read("inputs.json")
        if r["status"] == "finite" and r["kind"] == "ablation"
    ]
    with (RUN / "stationarity_audit.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


if __name__ == "__main__":
    main()
