"""Derive technical benchmark means and all-start endpoint readouts from scientific outputs."""

from __future__ import annotations

import csv
import json
from math import fsum
from pathlib import Path

import numpy as np

from paper2_alignment.endpoint_figure_inputs import file_digest


def technical_benchmark(
    path: Path,
) -> tuple[dict[str, list[float | None]], dict[str, tuple[int, int, int]], list[dict[str, str]]]:
    """Use every declared fixed/exposed technical row; no cached mean table is read."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    methods = ("A", "B", "E", "F", "G", "H", "I")
    strata = (("phase2a_zero_exposure", 32), ("phase2b_geometry_exposure", 20))
    matrix: dict[str, list[float | None]] = {}
    for method in methods:
        values = []
        for stratum, count in strata:
            for field in ("hard_worst_pair_f1", "numerical_pair_f1"):
                cohort = [
                    row
                    for row in rows
                    if row["method"] == method and row["stratum"] == stratum and row[field]
                ]
                if len({row["case"] for row in cohort}) != len(cohort):
                    raise ValueError("Duplicate technical case/readout.")
                if cohort and len(cohort) != count:
                    raise ValueError("Incomplete prespecified technical cohort.")
                values.append(fsum(float(row[field]) for row in cohort) / count if cohort else None)
        matrix[method] = values
    exposed = [row for row in rows if row["stratum"] == strata[1][0] and row["numerical_pair_f1"]]
    lookup = {(row["case"], row["method"]): float(row["numerical_pair_f1"]) for row in exposed}
    cases = sorted(case for case, method in lookup if method == "A")
    if len(cases) != 20:
        raise ValueError("Expected20exposedtechnicalpanels.")
    counts = {}
    for method in ("B", "E", "H", "I"):
        difference = [lookup[case, method] - lookup[case, "A"] for case in cases]
        counts[method] = (
            sum(value > 0 for value in difference),
            sum(value == 0 for value in difference),
            sum(value < 0 for value in difference),
        )
    return matrix, counts, rows


def endpoint_start_readouts(
    run: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[Path]]:
    """Recompute every stored initialization/native/selected plan's identity fraction."""
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    sources = [run / "config.json", run / "comparison.csv"]
    for name in ("reference_seal.json", "prediction_seal.json"):
        sources.append(run / name)
        for relative, expected in json.loads((run / name).read_text(encoding="utf-8")).items():
            path = (run / relative).resolve()
            if not path.is_relative_to(run.resolve()) or file_digest(path) != expected:
                raise ValueError("Endpoint readout seal failed: " + relative)
    with (run / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        comparison = list(csv.DictReader(stream))
    starts: list[dict[str, str]] = []
    for section in config["sections"]:
        case = section + "_768"
        reference = run / f"reference/{case}.npz"
        with np.load(reference, allow_pickle=False) as stored:
            source_ids, target_ids = stored["source_ids"], stored["target_ids"]
        mask = np.equal.outer(source_ids, target_ids)
        sources.append(reference)
        for method in config["methods"]:
            path = run / f"cases/{case}_{method}/plans.npz"
            sources.append(path)
            with np.load(path, allow_pickle=False) as stored:
                for name in stored.files:
                    plan = stored[name]
                    if (
                        plan.shape != mask.shape
                        or not np.isfinite(plan).all()
                        or plan.min() < 0
                        or abs(plan.sum() - 0.75) > 1e-8
                    ):
                        raise ValueError("Invalid stored endpoint plan: " + name)
                    identity = float(plan[mask].sum() / plan.sum())
                    if name == "selected":
                        (expected,) = [
                            row
                            for row in comparison
                            if row["case"] == case and row["method"] == method
                        ]
                        if abs(identity - float(expected["identity_mass"])) > 1e-12:
                            raise ValueError("Selected-plan score disagrees with comparison.csv.")
                    else:
                        # The selected plan is already represented by the comparison
                        # row; it is not counted a second time as an initialization.
                        starts.append(
                            {
                                "case": case,
                                "method": method,
                                "plan": name,
                                "identity_mass": repr(identity),
                            }
                        )
    return comparison, starts, sources
