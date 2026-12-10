"""Produce selected natural DLPFC contrasts from fresh sealed scores and plans."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import TypeAlias

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.natural_figure_inputs import read_csv, read_json, verify_files  # noqa: E402

MASS = 0.75
ARMS = ("P/P", "S/P", "S/S")
DIRECTIONS = ("source_to_target", "target_to_source")
Array: TypeAlias = NDArray[np.float64]


def normalized_plan_tv(first: Array, second: Array) -> float:
    """Return TV between equal-mass source-by-target couplings, each of mass 0.75."""
    if first.shape != second.shape or first.ndim != 2 or first.shape[0] != first.shape[1]:
        raise ValueError("Selected plans must share a square source-by-target shape.")
    for plan in (first, second):
        if not np.isfinite(plan).all() or plan.min() < -1e-8:
            raise ValueError("A selected plan is not finite and nonnegative.")
        if abs(float(plan.sum()) - MASS) > 1e-8:
            raise ValueError("A selected plan violates fixed transport mass.")
        if max(plan.sum(0).max(), plan.sum(1).max()) > 1 / len(plan) + 1e-8:
            raise ValueError("A selected plan exceeds fixed uniform capacity.")
    return float(np.abs(first - second).sum() / (2 * MASS))


def contrast_row(
    donor: str, direction: str, selected: dict[str, dict[str, str]], size: int, tv: float
) -> dict[str, object]:
    """Normalize recorded masses by fixed exposed capacity, preserving undefined strata."""
    counts = {int(selected[arm]["qualified_endpoint_count"]) for arm in ARMS}
    if len(counts) != 1 or not 0 <= next(iter(counts)) <= size:
        raise ValueError("Selected arms do not share the same fixed exposed population.")
    count = next(iter(counts))
    capacity = count / size
    same, coverage = {}, {}
    for arm in ARMS:
        row = selected[arm]
        same[arm] = float(row["same_mass"]) / capacity if count else None
        coverage[arm] = float(row["moved_mass"]) / capacity if count else None
        for field, value in (
            ("same_per_fixed_capacity", same[arm]),
            ("coverage_per_fixed_capacity", coverage[arm]),
        ):
            if value is None:
                if row[field] != "":
                    raise ValueError("A zero-exposure fraction must remain undefined.")
            elif abs(float(row[field]) - value) > 1e-12:
                raise ValueError("Recorded and independently normalized regional fractions differ.")
    same_pp, same_ss, same_sp = same["P/P"], same["S/S"], same["S/P"]
    coverage_pp, coverage_ss = coverage["P/P"], coverage["S/S"]
    return {
        "donor": donor,
        "direction": direction,
        "eligible_exposed_count": count,
        "same_pp": same["P/P"],
        "same_ss": same["S/S"],
        "delta_same_ss_minus_pp": None if same_pp is None or same_ss is None else same_ss - same_pp,
        "delta_same_sp_minus_pp": None if same_pp is None or same_sp is None else same_sp - same_pp,
        "coverage_pp": coverage["P/P"],
        "coverage_ss": coverage["S/S"],
        "delta_coverage_ss_minus_pp": (
            None if coverage_pp is None or coverage_ss is None else coverage_ss - coverage_pp
        ),
        "full_same_pp_of_mass": float(selected["P/P"]["full_same_mass"]) / MASS,
        "full_same_ss_of_mass": float(selected["S/S"]["full_same_mass"]) / MASS,
        "normalized_plan_tv_pp_ss": tv,
    }


def main() -> None:
    """Verify current inputs and exclusively write six selected-plan regional contrasts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    run = parser.parse_args().run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research") or not run.is_dir():
        raise ValueError("Select an existing research run in this isolated package.")
    outputs = [run / "selected_contrasts.csv", run / "selected_contrasts_inputs.json"]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Selected regional contrast outputs already exist.")
    scores, geometry = run / "regional_scores.csv", run / "geometry.json"
    verify_files(ROOT, run / "sha256_manifest.json", [scores, geometry])
    rows = read_csv(scores)
    sources = [scores, geometry, run / "prediction_seal.json"]
    contrasts = []
    for case in read_json(geometry):
        donor = case["case"]
        selected, plans = {}, {}
        for arm in ARMS:
            folder = run / "predictions" / (donor + "_" + arm.lower().replace("/", ""))
            paths = [folder / "status.json", folder / "plans.npz"]
            verify_files(ROOT, run / "prediction_seal.json", paths)
            status = read_json(paths[0])
            if status["status"] != "complete":
                raise ValueError("The selected prediction producer has not completed.")
            winner = min(range(len(status["starts"])), key=lambda i: status["starts"][i]["loss"])
            with np.load(paths[1], allow_pickle=False) as saved:
                plans[arm] = saved["plans"][winner].copy()
            for direction in DIRECTIONS:
                candidates = [
                    row
                    for row in rows
                    if row["donor"] == donor
                    and row["arm"] == arm
                    and row["direction"] == direction
                    and row["selected"] == "True"
                ]
                if len(candidates) != 1:
                    raise ValueError("A selected donor/arm/direction row is missing or duplicated.")
                record = candidates[0]
                if (
                    int(record["start"]) != winner
                    or abs(float(record["objective"]) - status["starts"][winner]["loss"]) > 1e-12
                ):
                    raise ValueError("A selected score is not from its own-loss minimum start.")
                selected[arm, direction] = record
            sources.extend(paths)
        if any(plan.shape != (384, 384) for plan in plans.values()):
            raise ValueError("The natural DLPFC protocol requires 384 endpoints per side.")
        tv = normalized_plan_tv(plans["P/P"], plans["S/S"])
        for direction in DIRECTIONS:
            contrasts.append(
                contrast_row(
                    donor, direction, {arm: selected[arm, direction] for arm in ARMS}, 384, tv
                )
            )
    if len(contrasts) != 6:
        raise ValueError("Expected all three donors and both scoring directions.")
    with outputs[0].open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    bindings = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }
    with outputs[1].open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            {
                "scientific_inputs_sha256": bindings,
                "current_producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "rows": len(contrasts),
                "new_fits": 0,
            },
            stream,
            indent=2,
        )
        stream.write("\n")
    print(json.dumps({"selected_regional_contrasts": len(contrasts), "new_fits": 0}))


if __name__ == "__main__":
    main()
