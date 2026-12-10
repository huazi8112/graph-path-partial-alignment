"""Verify feasible hard competitors by exact arithmetic on frozen binary costs."""

from __future__ import annotations

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]  # noqa: E402


def hard_pairs(plan: NDArray[Any], k: int) -> tuple[NDArray[Any], NDArray[Any]]:
    """Decode exactly k distinct row/column pairs, without reading identity references.

    ``plan`` is n by n. A dummy-augmented assignment maximizes the selected weights.
    Only capacity/cardinality feasibility is needed for a witness; decode optimality
    is not a claim about GW. Invalid cardinality raises ValueError.
    """
    n = len(plan)
    if plan.shape != (n, n) or not 0 < k < n:
        raise ValueError("Require a square plan and partial integral cardinality")
    cost = np.zeros((2 * n - k, 2 * n - k))
    cost[:n, :n] = -plan
    cost[n:, n:] = np.inf
    rows, cols = linear_sum_assignment(cost)
    keep = (rows < n) & (cols < n)
    if int(keep.sum()) != k:
        raise ValueError("Invalid fixed-cardinality hard decode")
    return rows[keep], cols[keep]


def exact_gap(matrices: list[NDArray[Any]]) -> tuple[Fraction, Fraction, Fraction]:
    """Return hard cost, reference cost and their improvement with exact float lifting.

    Four K by K arrays give hard-source, hard-target, reference-source and
    reference-target distances. Every finite IEEE float is treated as its exact binary
    rational value. Squared residuals use all ordered pairs and normalization 1/K².
    This certifies the frozen discrete model, not uncertain physical measurements.
    """
    if len(matrices) != 4:
        raise ValueError("Require four finite K by K distance arrays")
    k = len(matrices[0])
    if len(matrices) != 4 or any(m.shape != (k, k) or not np.isfinite(m).all() for m in matrices):
        raise ValueError("Require four finite K by K distance arrays")
    ratios = [[float(v).as_integer_ratio() for v in matrix.ravel()] for matrix in matrices]
    exponent = max(den.bit_length() - 1 for array in ratios for _, den in array)
    lifted = [
        [num << (exponent - (den.bit_length() - 1)) for num, den in array] for array in ratios
    ]
    costs = [sum((a - b) ** 2 for a, b in zip(lifted[i], lifted[i + 1])) for i in (0, 2)]
    denominator = k * k * (1 << (2 * exponent))
    hard, reference = (Fraction(value, denominator) for value in costs)
    return hard, reference, reference - hard


def main() -> None:
    """Write an append-only exact witness receipt after complete saved-plan verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_directory.resolve(), args.output.resolve()
    if not output.is_relative_to(run) or output.exists():
        raise ValueError("Use a new receipt in the frozen batch")
    assert (
        json.loads((run / "checks/independent_verification.json").read_text())["status"]
        == "PASS_WITH_DECLARED_SCOPE"
    )
    geometry = {
        "ambient_graph_gw": ("p", "p"),
        "source_restricted_graph_gw": ("s", "p"),
        "target_restricted_graph_gw": ("p", "s"),
        "restricted_graph_gw": ("s", "s"),
        "euclidean_gw": ("e", "e"),
    }
    with (run / "comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for entry in json.loads((run / "entries.json").read_text()):
        case = entry["case"]
        with np.load(run / "cases" / case / "inputs" / (case + ".npz"), allow_pickle=False) as raw:
            data = {key: raw[key] for key in raw.files if key.startswith(("source_", "target_"))}
        with np.load(run / "reference" / (case + ".npz"), allow_pickle=False) as raw:
            source, target = raw["source_ids"], raw["target_ids"]
        ix, iy = np.nonzero(np.equal.outer(source, target))
        for method, (x, y) in geometry.items():
            row = next(r for r in rows if r["case"] == case and r["method"] == method)
            if row["status"] != "RETURNED":
                records.append({"case": case, "method": method, "status": row["status"]})
                continue
            with np.load(
                run / "cases" / case / "cases" / f"{case}_{method}" / "plans.npz",
                allow_pickle=False,
            ) as raw:
                hx, hy = hard_pairs(raw["selected"], len(ix))
            dx, dy = data["source_" + x], data["target_" + y]
            hard, reference, gap = exact_gap(
                [dx[np.ix_(hx, hx)], dy[np.ix_(hy, hy)], dx[np.ix_(ix, ix)], dy[np.ix_(iy, iy)]]
            )
            records.append(
                {
                    "case": case,
                    "method": method,
                    "delta": entry["delta"],
                    "status": "CHECKED",
                    "source_indices": hx.tolist(),
                    "target_indices": hy.tolist(),
                    "capacity_exact": f"1/{len(source)}",
                    "mass_exact": str(Fraction(len(ix), len(source))),
                    "hard_loss_exact": str(hard),
                    "reference_loss_exact": str(reference),
                    "improvement_exact": str(gap),
                    "material_witness": gap > Fraction(1, 10**10),
                }
            )
    result = {
        "status": "PASS_WITH_FROZEN_BINARY_MODEL_SCOPE",
        "records": records,
        "material_witnesses": sum(r.get("material_witness", False) for r in records),
        "unique_geometry_material_witnesses": sum(
            r.get("material_witness", False) and r.get("delta") == 0.1 for r in records
        ),
        "scope": (
            "Exact feasible hard competitors for stored distance arrays; no GW refit, "
            "replacement of official plans, global optimizer-set identification "
            "or natural precision claim"
        ),
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}), flush=True)


if __name__ == "__main__":
    main()
