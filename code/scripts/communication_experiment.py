"""E03同预算探索运行；由run_research统一保存源码、配置与运行状态。"""

import csv
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from paper2_alignment.evaluation import score_identity
from paper2_alignment.experiment_controls import (
    CONDITIONS,
    make_initial_plans,
    make_relation_controls,
    relation_statistics,
    select_start,
)
from paper2_alignment.objective import AlignmentObjective
from paper2_alignment.partial_transport import solve_partial
from paper2_alignment.simulation import make_partial_pair


def run_communication(
    config: dict[str, Any],
    run: Path,
    write_json: Callable[[Path, Any], None],
    digest: Callable[[Path], str],
) -> dict[str, Any]:
    if tuple(config["conditions"]) != CONDITIONS:
        raise ValueError("E03-v1 requires the declared five ordered conditions.")
    started = time.perf_counter()
    cases, failures = [], []
    input_files = {}
    for seed in config["seeds"]:
        pair = make_partial_pair(config["reference_count"], seed)
        case_path = run / "cases" / ("seed_" + str(seed))
        case_path.mkdir(parents=True)
        controls, permutations = make_relation_controls(
            pair["source_relation"],
            pair["target_relation"],
            pair["source_coordinates"],
            pair["target_coordinates"],
            seed + config["control_seed_offset"],
            config["neighborhood_bandwidth"],
        )
        starts = make_initial_plans(
            pair["source_mass"],
            pair["target_mass"],
            pair["mass"],
            seed + config["initial_seed_offset"],
            config["random_starts"],
        )
        np.savez_compressed(case_path / "inputs.npz", **pair)
        np.savez_compressed(case_path / "initial_plans.npz", **starts)
        saved_controls = dict(permutations)
        for name, control_pair in controls.items():
            if control_pair is not None:
                saved_controls[name + "_source"], saved_controls[name + "_target"] = control_pair
        np.savez_compressed(case_path / "controls.npz", **saved_controls)
        for name in ["inputs.npz", "initial_plans.npz", "controls.npz"]:
            path = case_path / name
            input_files[path.relative_to(run).as_posix()] = digest(path)
        case = {
            "seed": seed,
            "source_count": len(pair["source_ids"]),
            "target_count": len(pair["target_ids"]),
            "mass": pair["mass"],
            "initial_pool_sha256": digest(case_path / "initial_plans.npz"),
            "conditions": {},
        }
        for name, communication in controls.items():
            condition_path = case_path / name
            condition_path.mkdir()
            relations = [
                (
                    "geometry",
                    pair["source_geometry"],
                    pair["target_geometry"],
                    config["geometry_weight"],
                )
            ]
            statistics = None
            if communication is not None:
                relations.append(("communication", *communication, config["communication_weight"]))
                statistics = {
                    side: relation_statistics(matrix)
                    for side, matrix in zip(["source", "target"], communication)
                }
            objective = AlignmentObjective(pair["feature_cost"], relations, pair["mass"])
            records = []
            for start_name, initial in starts.items():
                output = condition_path / start_name
                output.mkdir()
                record = {"start": start_name, "initial_pool_sha256": case["initial_pool_sha256"]}
                print("E03", seed, name, start_name, flush=True)
                if time.perf_counter() - started > config["experiment_time_budget_seconds"]:
                    record.update(
                        status="skipped_total_time_budget", feasible=False, converged=False
                    )
                    failures.append({"seed": seed, "condition": name, **record})
                else:
                    try:
                        result = solve_partial(
                            objective,
                            pair["source_mass"],
                            pair["target_mass"],
                            initial_plan=initial,
                            max_iterations=config["max_iterations"],
                            tolerance=config["tolerance"],
                            feasibility_tolerance=config["feasibility_tolerance"],
                            time_budget_seconds=config["time_budget_seconds"],
                        )
                        plan = result.pop("plan")
                        np.savez_compressed(output / "prediction.npz", plan=plan)
                        write_json(output / "solver.json", result)
                        scores = score_identity(
                            plan,
                            pair["source_ids"],
                            pair["target_ids"],
                            pair["source_mass"],
                            pair["target_mass"],
                        )
                        record.update(
                            status=result["status"],
                            feasible=result["feasible"],
                            converged=result["converged"],
                            objective=result["objective"],
                            seconds=result["seconds"],
                            residuals=result["residuals"],
                            scores=scores,
                            prediction_sha256=digest(output / "prediction.npz"),
                        )
                    except Exception as error:
                        traceback.print_exc()
                        record.update(
                            status="failed",
                            feasible=False,
                            converged=False,
                            error_type=type(error).__name__,
                            error=str(error),
                        )
                        failures.append({"seed": seed, "condition": name, **record})
                records.append(record)
                write_json(output / "metrics.json", record)
            selected = select_start(records)
            condition = {"relation_statistics": statistics, "starts": records, "selected": selected}
            case["conditions"][name] = condition
            write_json(condition_path / "selection.json", condition)
        cases.append(case)
        write_json(run / "metrics.json", {"cases": cases, "failures": failures, "partial": True})
    write_json(
        run / "input_manifest.json",
        {
            "type": "pure exploratory simulation",
            "generator": "make_partial_pair",
            "seeds": config["seeds"],
            "reference_count": config["reference_count"],
            "mass_rule": "known intersection size / reference_count; inherited 1/N capacities",
            "label_use": (
                "IDs used for scoring and known-m simulation construction, "
                "never objective or start selection"
            ),
            "files": input_files,
        },
    )
    summary = summarize(cases)
    write_json(run / "summary.json", summary)
    write_table(run / "selected_scores.csv", cases)
    return {
        "cases": cases,
        "summary": summary,
        "failures": failures,
        "partial": False,
        "scope": config["scope"],
        "selection": config["selection"],
    }


def summarize(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary = {}
    for name in CONDITIONS:
        selected = [case["conditions"][name]["selected"] for case in cases]
        selected = [record for record in selected if record is not None]
        deltas = []
        for case in cases:
            current = case["conditions"][name]["selected"]
            baseline = case["conditions"]["none"]["selected"]
            if current is not None and baseline is not None:
                deltas.append(
                    current["scores"]["correct_identity_mass_fraction"]
                    - baseline["scores"]["correct_identity_mass_fraction"]
                )
        summary[name] = {
            "selected_count": len(selected),
            "converged_count": sum(record["converged"] for record in selected),
            "mean_identity_fraction": (
                float(
                    np.mean(
                        [record["scores"]["correct_identity_mass_fraction"] for record in selected]
                    )
                )
                if selected
                else None
            ),
            "paired_delta_vs_none": deltas,
            "mean_paired_delta": float(np.mean(deltas)) if deltas else None,
            "improved_tied_worse": [
                sum(delta > 1e-12 for delta in deltas),
                sum(abs(delta) <= 1e-12 for delta in deltas),
                sum(delta < -1e-12 for delta in deltas),
            ],
        }
    return summary


def write_table(path: Path, cases: list[dict[str, Any]]) -> None:
    rows = []
    for case in cases:
        for name, condition in case["conditions"].items():
            record = condition["selected"]
            if record is not None:
                rows.append(
                    {
                        "seed": case["seed"],
                        "condition": name,
                        "selected_start": record["start"],
                        "converged": record["converged"],
                        "solver_status": record["status"],
                        "objective_within_condition_only": record["objective"],
                        **record["scores"],
                    }
                )
    if rows:
        with Path(path).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
