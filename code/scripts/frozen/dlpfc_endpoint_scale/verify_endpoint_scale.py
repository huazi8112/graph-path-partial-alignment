"""Check sealed plans, nested identities and optional exact objective witnesses."""

from __future__ import annotations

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
from collections import defaultdict  # noqa: E402
from fractions import Fraction  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root


def exact_hard_loss(cx: NDArray[np.float64], cy: NDArray[np.float64]) -> Fraction:
    """Score matched distance submatrices exactly at their saved dyadic values."""
    # A power of two clears every binary denominator without changing the stored values.
    binary = [[float(v).as_integer_ratio() for v in m.ravel()] for m in (cx, cy)]
    denominator = max(d for entries in binary for _, d in entries)
    left, right = ([n * (denominator // d) for n, d in entries] for entries in binary)
    return Fraction(
        sum((a - b) ** 2 for a, b in zip(left, right, strict=True)), denominator**2 * len(cx) ** 2
    )


def check_nested(records: list[dict[str, Any]]) -> None:
    """Verify nested endpoints per side and exactly three quarters shared at each size."""
    seen: dict[str, tuple[set[int], set[int]]] = {}
    for case in sorted(records, key=lambda row: (row["section"], row["n"])):
        name, n = case["case"], case["n"]
        with np.load(_frozen_input(RUN / "reference" / f"{name}.npz"), allow_pickle=False) as raw:
            source = set(raw["source_rows"].tolist())
            target = set(raw["target_rows"].tolist())
        assert len(source) == len(target) == n and len(source & target) == 3 * n // 4
        old_left, old_right = seen.get(case["section"], (set(), set()))
        assert old_left <= source and old_right <= target
        seen[case["section"]] = (source, target)


def check_run() -> dict[str, Any]:
    """Independently check the output capacities and score previously sealed predictions."""
    from hashlib import sha256  # noqa: E402

    for name in ("input_seal.json", "reference_seal.json", "prediction_seal.json"):
        sealed = json.loads((_frozen_input(RUN / name)).read_text(encoding="utf-8"))
        for rel, expected in sealed.items():
            assert (
                sha256(_frozen_input((_frozen_input(ROOT / rel)).read_bytes())).hexdigest()
                == expected
            )
    geometry = json.loads((_frozen_input(RUN / "geometry.json")).read_text(encoding="utf-8"))
    config = json.loads((_frozen_input(RUN / "config.json")).read_text(encoding="utf-8"))
    check_nested(geometry)
    with (_frozen_input(RUN / "per_panel_results.csv")).open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(geometry) * len(config["arms"])
    grouped = defaultdict(list)
    checked = 0
    exact_witnesses = []
    maximum_violation = 0.0
    for row in rows:
        arm, case, n = row["arm"], row["case"], int(row["n"])
        if row["status"] != "complete":
            continue
        target = RUN / "predictions" / f"{case}_{arm.replace('/', '')}"
        with np.load(_frozen_input(target / "plans.npz"), allow_pickle=False) as p:
            plans = p["plans"]
        assert plans.shape == (1 + config["random_starts"], n, n)
        violation = max(
            abs(plans.sum(axis=(1, 2)) - config["transport_mass"]).max(),
            plans.sum(axis=1).max() - 1 / n,
            plans.sum(axis=2).max() - 1 / n,
            -plans.min(),
        )
        assert violation <= config["feasibility_tolerance"]
        assert np.isfinite(plans).all()
        maximum_violation = max(maximum_violation, float(violation))
        checked += len(plans)
        selected = plans[int(row["selected_start"])]
        with np.load(_frozen_input(RUN / "reference" / f"{case}.npz"), allow_pickle=False) as ref:
            mask = np.equal.outer(ref["source_rows"], ref["target_rows"])
        value = float(selected[mask].sum() / config["transport_mass"])
        assert np.isclose(value, float(row["identity_mass"]), rtol=0, atol=1e-12)
        grouped[n, arm].append(
            {"case": case, "identity_mass": value, "seconds": float(row["seconds"])}
        )
        if row["reference_disproved"] != "True":
            continue
        # Claim a strict witness only for a reconstructed feasible hard plan.
        rounded = np.rint(selected * n).astype(np.int64)
        valid = (
            np.max(np.abs(rounded / n - selected)) <= config["feasibility_tolerance"]
            and rounded.min() >= 0
            and rounded.sum() == 3 * n // 4
            and rounded.sum(axis=0).max() <= 1
            and rounded.sum(axis=1).max() <= 1
        )
        if not valid:
            continue
        with np.load(
            _frozen_input(RUN / "case_inputs" / f"{case}.npz"), allow_pickle=False
        ) as inputs:
            names = {
                "P/S": ("source_p", "target_s"),
                "S/S": ("source_s", "target_s"),
                "E/E": ("source_e", "target_e"),
            }
            lx, ly = (inputs[k] for k in names[arm])
        a, b = np.nonzero(mask)
        i, j = np.nonzero(rounded)
        candidate_loss = exact_hard_loss(lx[np.ix_(i, i)], ly[np.ix_(j, j)])
        ref_loss = exact_hard_loss(lx[np.ix_(a, a)], ly[np.ix_(b, b)])
        assert candidate_loss < ref_loss
        exact_witnesses.append(
            {
                "case": case,
                "arm": arm,
                "reference_exact": str(ref_loss),
                "candidate_exact": str(candidate_loss),
                "candidate_edges": np.column_stack((i, j)).tolist(),
            }
        )
    return {
        "checked_feasible_plans": checked,
        "maximum_capacity_mass_violation": maximum_violation,
        "panels_by_scale_and_arm": {f"{n}_{arm}": v for (n, arm), v in sorted(grouped.items())},
        "certified_hard_witnesses": exact_witnesses,
        "nested_identity_check": "passed",
    }


if __name__ == "__main__":
    with (RUN / "independent_verification.json").open(
        "x", encoding="utf-8", newline="\n"
    ) as stream:
        json.dump(check_run(), stream, indent=2, allow_nan=False)
        stream.write("\n")
