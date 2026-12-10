"""Aggregate saved P11-1 predictions and failed attempts without solving again."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)

import numpy as np  # noqa: E402


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Read one completed registered batch and write exclusive summary artifacts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-directory", required=True)
    args = parser.parse_args()
    run = (ROOT / args.run_directory).resolve()
    if not run.is_relative_to(ROOT / "runs/research"):
        raise ValueError("Run must be within project research results.")
    effective = _read(run / "effective_case_index.json")
    extension = _read(run / "extension_case_index.json")
    cases = effective + extension
    with (run / "real_evaluation.csv").open(encoding="utf-8", newline="") as stream:
        evaluations = {
            (row["dataset"], row["track"], row["method"]): row for row in csv.DictReader(stream)
        }
    records, resources = [], []
    for case in cases:
        folder = run / case["path"]
        metric = _read(folder / "metrics.json")
        resource = _read(folder / "resources.json")
        certificate = metric.pop("certificate")
        identity = tuple(case[key] for key in ("dataset", "track", "method"))
        record = {
            **metric,
            "path": case["path"],
            "execution_status": _read(folder / "status.json")["status"],
            "seconds": resource["seconds"],
            "sampled_peak_rss_mib": resource["peak_rss_mib"],
            "dual_gap": certificate.get("duality_gap"),
            "fw_gap": certificate.get("fw_gap"),
            "stationarity_pass": certificate.get("stationarity_pass"),
            "oracle_available": False,
            "point_truth_available": False,
        }
        if metric["spots_per_slice"] == 300:
            for key, value in evaluations[identity].items():
                if key not in record:
                    record[key] = value
        records.append(record)
    all_attempts = _read(run / "case_index.json") + extension
    all_attempts += _read(run / "solver_repair_001/case_index.json")
    for case in all_attempts:
        folder = run / case["path"]
        resources.append(
            {
                **case,
                **_read(folder / "resources.json"),
                **_read(folder / "status.json"),
            }
        )
    equivalent = []
    for dataset in ("dlpfc", "mouse"):
        pair = [
            next(
                c
                for c in effective
                if c["dataset"] == dataset
                and c["track"] == "supplied_075"
                and c["method"] == method
            )
            for method in ("paste2_common", "partial_fgw_050")
        ]
        plans = [np.load(run / c["path"] / "plan.npy", allow_pickle=False) for c in pair]
        equivalent.append(
            {
                "dataset": dataset,
                "comparison": "paste2_common versus partial_fgw_050",
                "maximum_plan_difference": float(np.max(np.abs(plans[0] - plans[1]))),
                "interpretation": "Two solver implementations of the same adapted objective.",
            }
        )
    _csv(run / "per_case_results.csv", records)
    _csv(run / "resource_records.csv", resources)
    summary = {
        "effective_cases": len(effective),
        "extension_cases": len(extension),
        "completed_plan_outputs": len(records),
        "attempts": len(resources),
        "retained_failed_attempts": sum(r["status"] == "FAIL" for r in resources),
        "maximum_capacity_residual": max(r["residual"] for r in records),
        "maximum_recorded_fw_gap": max(r["fw_gap"] or 0 for r in records),
        "maximum_recorded_absolute_dual_gap": max(abs(r["dual_gap"] or 0) for r in records),
        "zero_estimated_cases": sum(r["track"] == "estimated" and r["mass"] == 0 for r in records),
        "same_objective_comparison": equivalent,
        "natural_pair_count": 2,
        "inference": "Descriptive diagnostics only; method and track repeats are not replicates.",
    }
    with (run / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
