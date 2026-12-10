"""Independently recalculate sealed controlled-test outputs without any solver import."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

GEOMETRY = {
    "ambient_graph_gw": ("p", "p"),
    "source_restricted_graph_gw": ("s", "p"),
    "target_restricted_graph_gw": ("p", "s"),
    "restricted_graph_gw": ("s", "s"),
    "euclidean_gw": ("e", "e"),
}


def verify(run: Path) -> dict[str, Any]:
    """Check all sealed cases, including missing/failed outputs and empty common sets.

    ``run`` is the frozen technical batch, with n by n plans, parent-row identity
    references and native-pitch coordinates. The returned receipt contains all case
    metrics and explicit scope. A changed byte or score mismatch raises an assertion.
    """
    for name in ("input_seal.json", "reference_seal.json", "prediction_seal.json"):
        for rel, expected in json.loads((run / name).read_text()).items():
            assert sha256(run / rel) == expected, (name, rel)
    cfg = json.loads((run / "config.json").read_text())
    entries = json.loads((run / "entries.json").read_text())
    with (run / "comparison.csv").open(newline="") as stream:
        saved = {(r["case"], r["method"]): r for r in csv.DictReader(stream)}
    assert len(saved) == 432 and len(entries) == 48
    checked: list[dict[str, Any]] = []
    shared_exact = []
    all_plan_count = 0
    max_residual = 0.0
    for entry in entries:
        case, mass, n = entry["case"], entry["mass"], cfg["nodes_per_side"]
        work = run / "cases" / case
        with np.load(work / "inputs" / (case + ".npz"), allow_pickle=False) as raw:
            data = {k: raw[k] for k in raw.files}
        with np.load(run / "reference" / (case + ".npz"), allow_pickle=False) as ref:
            si, tj = ref["source_ids"], ref["target_ids"]
        pairs = np.equal.outer(si, tj)
        source_known, target_known = pairs.any(1), pairs.any(0)
        assert int(pairs.sum()) == round(mass * n)
        ix, iy = np.nonzero(pairs)
        identical = np.equal(data["source_counts"][ix], data["target_counts"][iy]).all(1)
        shared_exact.append(
            {
                "case": case,
                "shared_pairs": len(ix),
                "exact_expression_pairs": int(identical.sum()),
                "shared_libraries_equal_by_design": bool(
                    np.array_equal(
                        data["source_counts"][ix].sum(1), data["target_counts"][iy].sum(1)
                    )
                ),
            }
        )
        state: dict[str, Any] = {}
        for method in cfg["methods"]:
            row = saved[case, method]
            if row["status"] != "RETURNED":
                checked.append({"case": case, "method": method, "status": row["status"]})
                continue
            directory = work / "cases" / f"{case}_{method}"
            with np.load(directory / "plans.npz", allow_pickle=False) as raw:
                for key in raw.files:
                    current = raw[key]
                    assert (
                        current.shape == (n, n)
                        and np.isfinite(current).all()
                        and current.min() >= 0
                    )
                    residual = max(
                        abs(float(current.sum()) - mass),
                        float(max(current.sum(0).max(), current.sum(1).max()) - 1 / n),
                        0,
                    )
                    assert residual < 1e-8
                    max_residual = max(max_residual, residual)
                    all_plan_count += 1
                plan = raw["selected"].copy()
            r, c = plan.sum(1), plan.sum(0)
            scalar = {
                "identity_mass": float(plan[pairs].sum() / plan.sum()),
                "support_mass": float((r[source_known].sum() + c[target_known].sum()) / (2 * mass)),
            }
            arrays: dict[str, NDArray[Any]] = {}
            for side, marginal, donor_xy, receiver_xy, weights, known in (
                ("source", r, data["target_xy"], data["source_xy"], plan, source_known),
                ("target", c, data["source_xy"], data["target_xy"], plan.T, target_known),
            ):
                covered = marginal > 1e-12
                pred = np.zeros_like(receiver_xy)
                pred[covered] = weights[covered] @ donor_xy / marginal[covered, None]
                error = np.linalg.norm(pred - receiver_xy, axis=1)
                length = np.linalg.norm(receiver_xy.max(0) - receiver_xy.min(0))
                scalar[side + "_rejection_loss"] = float(
                    sum(error[j] / length if covered[j] else 1.0 for j in np.flatnonzero(known))
                    / int(known.sum())
                )
                arrays[side + "_covered_known"] = covered & known
                arrays[side + "_error"] = error
                assert int(row[side + "_known_n"]) == int(known.sum())
                assert int(row[side + "_covered_known_n"]) == int((known & covered).sum())
            for key, value in scalar.items():
                assert abs(float(row[key]) - value) < 1e-10, (case, method, key)
            item = {"case": case, "method": method, "status": "RETURNED", **scalar}
            if method in GEOMETRY:
                x, y = GEOMETRY[method]
                dx, dy = data["source_" + x], data["target_" + y]
                a = float(r @ (dx * dx) @ r)
                b = float(c @ (dy * dy) @ c)
                cross = float(np.sum((dx @ plan @ dy.T) * plan))
                objective = (a + b - 2 * cross) / mass**2
                reference = float(
                    sum(
                        (dx[ix[a], ix[b]] - dy[iy[a], iy[b]]) ** 2
                        for a in range(len(ix))
                        for b in range(len(ix))
                    )
                    / len(ix) ** 2
                )
                assert abs(objective - float(row["returned_geometric_loss"])) < 1e-9
                assert abs(reference - float(row["identity_reference_loss"])) < 1e-12
                status = (
                    "REFERENCE_BEATEN"
                    if objective < reference - 1e-10
                    else (
                        "RETURN_BEATEN_BY_REFERENCE"
                        if objective > reference + 1e-10
                        else "NOT_SEPARATED"
                    )
                )
                assert status == row["objective_status"]
                item.update(
                    returned_geometric_loss=objective,
                    identity_reference_loss=reference,
                    objective_status=status,
                )
            state[method] = arrays
            checked.append(item)
        for group, methods in (("all_nine", cfg["methods"]), ("four_arms", list(GEOMETRY)[:4])):
            complete = all(m in state for m in methods)
            for side in ("source", "target"):
                common = (
                    np.logical_and.reduce([state[m][side + "_covered_known"] for m in methods])
                    if complete
                    else np.zeros(n, dtype=bool)
                )
                for method in methods:
                    if method not in state:
                        continue
                    row = saved[case, method]
                    if complete:
                        assert int(row[f"{group}_{side}_common_n"]) == int(common.sum())
                    if common.any():
                        assert (
                            abs(
                                float(state[method][side + "_error"][common].mean())
                                - float(row[f"{group}_{side}_common_error"])
                            )
                            < 1e-10
                        )
                    else:
                        assert row[f"{group}_{side}_common_error"] == ""
    return {
        "status": "PASS_WITH_DECLARED_SCOPE",
        "cases": 48,
        "configuration_slots": 432,
        "all_stored_couplings_checked": all_plan_count,
        "maximum_feasibility_residual": max_residual,
        "metrics": checked,
        "expression_check": shared_exact,
        "scope": (
            "Independent arithmetic on actual sealed arrays; no solver, parameter tuning, "
            "raw-count regeneration or independent-natural validation"
        ),
    }


def main() -> None:
    """Write a new receipt inside the chosen batch; never overwrite an old check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_directory.resolve(), args.output.resolve()
    if not run.is_relative_to(ROOT / "runs") or not output.is_relative_to(run) or output.exists():
        raise ValueError("Use a new receipt within the frozen batch")
    result = verify(run)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "slots": 432,
                "stored_couplings": result["all_stored_couplings_checked"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
