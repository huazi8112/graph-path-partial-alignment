"""Independently reconstruct the exact recorded cross-term certificates."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))


from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


from fractions import Fraction  # noqa: E402
from itertools import combinations, permutations, product  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from prepare_panels import RUN, rows, write_json  # noqa: E402
from run_panels import json_read, panel_arrays, validate_seal  # noqa: E402


def verify(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use direct rational kernel entries and rebuild integer matching vertices."""
    nodes = list(product(range(6), repeat=2))
    positions = {ij: index for index, ij in enumerate(nodes)}
    candidates = np.asarray(
        [
            [positions[ij] for ij in zip(a, b, strict=True)]
            for b in permutations(range(6), 4)
            for a in combinations(range(6), 4)
        ],
        dtype=np.int64,
    )
    assert len(candidates) == 5400
    result = []
    registered = {r["case"]: r for r in rows(RUN / "bilinear_audit.csv")}
    for record in cases:
        case = record["case"]
        arrays = panel_arrays(case)
        a, b = arrays["ambient_x"], arrays["target"]
        reference = json_read(f"reference/{case}.json")["reference"]
        ref_ids = [positions[tuple(pair)] for pair in sorted(reference)]
        pair_costs = [
            (Fraction.from_float(float(a[i, k])) - Fraction.from_float(float(b[j, l]))) ** 2
            for (i, j), (k, l) in product(nodes, repeat=2)
        ]
        denom = max(f.denominator for f in pair_costs)
        blocks = np.asarray(
            [f.numerator * (denom // f.denominator) for f in pair_costs],
            dtype=object,
        ).reshape(36, 36)
        values = blocks[np.ix_(ref_ids, ref_ids)]
        ref_units = values.sum()
        assert Fraction(ref_units, 16 * denom) == Fraction(registered[case]["hard_reference_loss"])
        margins = []
        for batch in np.array_split(candidates, 30):
            linear = (
                blocks[batch[:, 0]]
                + blocks[batch[:, 1]]
                + blocks[batch[:, 2]]
                + blocks[batch[:, 3]]
            ).reshape(len(batch), 6, 6)
            minima_for_rows = np.min(linear, axis=2)
            minima_for_cols = np.min(linear, axis=1)
            left = np.partition(minima_for_rows, kth=3, axis=1)[:, :4].sum(axis=1)
            right = np.partition(minima_for_cols, kth=3, axis=1)[:, :4].sum(axis=1)
            lower = np.maximum(left, right)
            assert not np.any(lower < ref_units)
            other = np.any(batch != ref_ids, axis=1)
            margins.append(int((min(lower[other]) - ref_units)))
        result.append(
            dict(
                case=case,
                verified_candidate_count=len(candidates),
                min_other_cross_term_lower_gap=str(Fraction(min(margins), 16 * denom)),
            )
        )
    return result


def main() -> None:
    """Confirm the certificate using a separate kernel construction and ordering."""
    for tag in ("input_seal.json", "core_seal.json", "native_seal.json"):
        validate_seal(tag, allow_reference=True)
    cases = [
        row
        for row in json_read("inputs.json")
        if row["kind"] == "ablation" and row["status"] == "finite"
    ]
    write_json(RUN / "bilinear_independent_verification.json", verify(cases))


if __name__ == "__main__":
    main()
