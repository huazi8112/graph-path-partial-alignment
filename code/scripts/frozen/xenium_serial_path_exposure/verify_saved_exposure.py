"""Re-score sealed distance arrays and bound objective perturbation on all soft plans."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import argparse  # noqa: E402
import json  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from project_runtime import sha256  # noqa: E402

FloatArray: TypeAlias = NDArray[np.float64]
CAP_OVER_MASS_SQUARED = (Fraction(1, 192) / Fraction(3, 4)) ** 2


def contraction_bound(first: FloatArray, second: FloatArray, fixed: FloatArray) -> Fraction:
    """Bound the loss change when changing this side only, using exact float values."""
    low = Fraction.from_float(float(fixed.min()))
    high = Fraction.from_float(float(fixed.max()))
    pos = first != second
    total = Fraction(0)
    for a, b in zip(first[pos], second[pos], strict=True):
        before, after = Fraction.from_float(float(a)), Fraction.from_float(float(b))
        extremum = max(abs(before + after - 2 * low), abs(before + after - 2 * high))
        total += abs(before - after) * extremum
    return CAP_OVER_MASS_SQUARED * total


def scoped_bound(
    left_before: FloatArray,
    left_after: FloatArray,
    right_before: FloatArray,
    right_after: FloatArray,
) -> dict[str, int | float]:
    """Use the tighter order of a two-sided telescoping objective difference."""
    delta = min(
        contraction_bound(left_before, left_after, right_before)
        + contraction_bound(right_before, right_after, left_after),
        contraction_bound(right_before, right_after, left_before)
        + contraction_bound(left_before, left_after, right_after),
    )
    return {
        "exact_fraction_numerator": delta.numerator,
        "exact_fraction_denominator": delta.denominator,
        "approximate_bound": float(delta),
    }


def check(root: Path, run: Path) -> dict[str, Any]:
    """Independently verify saved matrices, native identities and panel denominators."""
    status = json.loads((_frozen_input(run / "geometry_results.json")).read_text(encoding="utf-8"))
    frame = root / "runs/quality/xenium_serial_input_intake_001/geometry_input"
    config = json.loads((_frozen_input(run / "effective_config.json")).read_text(encoding="utf-8"))
    for name, digest in config["input_sha256"].items():
        if sha256(_frozen_input(frame / name)) != digest:
            raise ValueError(f"Geometry input fingerprint has changed: {name}.")

    tables: dict[str, list[FloatArray]] = {}
    for name, record in status["sections"].items():
        panel = record["panel"]
        with (
            np.load(_frozen_input(run / f"{name}_distances.npz"), allow_pickle=False) as arrays,
            np.load(_frozen_input(frame / f"{name}_native.npz"), allow_pickle=False) as native,
        ):
            index = arrays["native_row_index"]
            if (
                len(np.unique(index)) != 192
                or not np.array_equal(arrays["xy_um"], native["xy_um"][index])
                or not np.array_equal(arrays["cell_ids"], native["cell_ids"][index])
            ):
                raise ValueError(f"Frozen panel identities do not match {name}.")
            amb, rest, inward = [arrays[f"{arm}_um"] for arm in ("ambient", "restricted", "inward")]
        for distances in (amb, rest, inward):
            if (
                distances.shape != (192, 192)
                or not np.isfinite(distances).all()
                or not np.all(distances >= 0)
                or not np.array_equal(distances, distances.T)
                or not np.all(distances.diagonal() == 0)
            ):
                raise ValueError(f"Invalid distance matrix for {name}.")
        tri = np.triu_indices(192, 1)
        scale = float(np.median(amb[tri]))
        threshold = config["path_change_tolerance"] * scale
        nominal_delta, inward_delta = (rest - amb)[tri], (inward - amb)[tri]
        first, second = nominal_delta > threshold, inward_delta > threshold
        if (
            len(first) != panel["pairs"]
            or float(threshold) != panel["tolerance_um"]
            or int(first.sum()) != panel["nominal_longer"]
            or int(second.sum()) != panel["inward_longer"]
            or int((first & second).sum()) != panel["longer_under_both_boundaries"]
            or np.any(nominal_delta < -threshold)
            or np.any(inward_delta < nominal_delta - threshold)
        ):
            raise ValueError(f"Panel statistics or monotonicity failed for {name}.")
        tables[name] = [array / scale for array in (amb, rest, inward)]

    left, right = tables["Rep1"], tables["Rep2"]
    return {
        "status": "pass",
        "strategy": "recompute panel statistics from distance arrays and bind native cell IDs",
        "coordinate_data_scope": "no scoring landmarks were opened",
        "perturbation_bound_conditions": {
            "capacity": "1/192 per row and column",
            "mass": "3/4",
            "normalization": "section-wise ambient median and objective scaled by mass squared",
            "objective": "fixed-plan squared partial GW",
        },
        "nominal_uniform_fixed_plan_bound": scoped_bound(left[0], left[1], right[0], right[1]),
        "inward_uniform_fixed_plan_bound": scoped_bound(left[0], left[2], right[0], right[2]),
    }


def main() -> None:
    """Audit the preserved Xenium preflight without re-solving graph paths."""
    root = _FROZEN.output_root
    run = root / "runs/research/xenium_serial_path_exposure_001"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    result = check(root, run)
    receipt = run / "verification.json"
    if args.verify_existing:
        if json.loads(_frozen_input(receipt).read_text(encoding="utf-8")) != result:
            raise ValueError("Saved verification differs from recomputation.")
        print("PASS: panel metrics and exact rational bounds reproduce.")
        return
    with receipt.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
