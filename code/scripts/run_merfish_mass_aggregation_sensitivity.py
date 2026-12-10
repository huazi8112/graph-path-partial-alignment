"""Run one fixed offline mass-by-aggregation sensitivity batch on admitted MERFISH data."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402

import run_merfish_complete_baselines as common  # noqa: E402
import run_merfish_native_paste2 as native  # noqa: E402
from paper2_alignment.mass_aggregation_summary import summarize_grid  # noqa: E402
from paper2_alignment.transport_landmark_evaluation import evaluate_landmarks  # noqa: E402
from paper2_alignment.weighted_baseline_transport import partial_transport  # noqa: E402
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/merfish_mass_aggregation_sensitivity_v1.json"
read_json, write_json, write_csv = common.read_json, common.write_json, common.write_csv


def identical_arrays(left: Path, right: Path) -> None:
    """Require exact array identities while ignoring ZIP timestamps."""
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        if a.files != b.files or any(not np.array_equal(a[key], b[key]) for key in a.files):
            raise ValueError(f"Historical 300-atom control differs: {left.name}")


def copy_case(source: Path, target: Path) -> dict[str, Any]:
    """Reuse immutable selected and all-native plans without refitting the control."""
    copied = {}
    for name in ("plans.npz", "result.json", "status.json", "resources.json"):
        path = source / name
        shutil.copyfile(path, target / name)
        copied[name] = sha256(path)
    write_json(
        target / "reuse_binding.json",
        {
            "source": source.relative_to(ROOT).as_posix(),
            "sha256": copied,
            "new_fit": False,
        },
    )
    return {
        "returncode": 0,
        "timed_out": False,
        "supervisor_error": None,
        "reuse": source.relative_to(ROOT).as_posix(),
        "seconds": 0.0,
    }


def prepare_native_control(branch: Path, common_branch: Path, cfg: dict[str, Any]) -> None:
    """Reuse the native 300-atom feature fit and form only the new mass-0.5 starts."""
    prior = ROOT / cfg["historical_control"]
    for name in ("native_representation.npz", "metadata.json", "provenance.json"):
        shutil.copyfile(prior / "preprocess" / name, branch / "preprocess" / name)
    shutil.copyfile(prior / "inputs/common_inputs.npz", branch / "inputs/common_inputs.npz")
    (branch / "initializations").mkdir()
    with np.load(branch / "inputs/common_inputs.npz", allow_pickle=False) as raw:
        matrix, a, b = raw["expression"], raw["a"], raw["b"]
    for track, mass in cfg["tracks"].items():
        previous = prior / "initializations" / f"{track}.npz"
        if previous.exists():
            shutil.copyfile(previous, branch / "initializations" / previous.name)
        else:
            with np.load(common_branch / "initializations" / f"{track}.npz") as raw:
                starts = {name: raw[name].copy() for name in cfg["starts"]}
            solved = partial_transport(matrix, a, b, mass, ROOT, cfg)
            starts["expression_ot"] = solved.pop("plan")
            np.savez_compressed(branch / "initializations" / f"{track}.npz", **starts)
            write_json(branch / "initializations" / f"{track}.json", solved)
    write_json(
        branch / "preprocess/reuse_binding.json",
        {
            "source": prior.relative_to(ROOT).as_posix(),
            "native_feature_refits": 0,
            "note": "The identical 300-atom representation retains its original native features",
        },
    )


def prepare(run: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Prepare every representation and declared start without reading reference coordinates."""
    tracks = {f"supplied_{round(100 * mass):03}": mass for mass in cfg["masses"]}
    cases: list[dict[str, Any]] = []
    root = run / "representations"
    root.mkdir()
    for atoms in cfg["atom_counts"]:
        directory = root / f"atoms_{atoms:03}"
        directory.mkdir()
        branch = directory / "common"
        branch.mkdir()
        base = read_json(ROOT / cfg["common_config"])
        base.update(atoms=atoms, tracks=tracks, stop_rule=cfg["stop_rule"], role=cfg["role"])
        write_json(branch / "effective_config.json", base)
        common.prepare_inputs(branch, base)
        if atoms == 300:
            prior = ROOT / cfg["common_control"]
            for name in ("common_inputs.npz", "source_atoms.npz", "target_atoms.npz"):
                identical_arrays(branch / "inputs" / name, prior / "inputs" / name)
            for track in ("supplied_075", "supplied_100"):
                identical_arrays(
                    branch / "initializations" / f"{track}.npz",
                    prior / "initializations" / f"{track}.npz",
                )
        (branch / "cases").mkdir()
        common_cases = []
        for track, mass in tracks.items():
            for method in base["methods"]:
                case = {
                    "case_id": f"{track}_{method}",
                    "track": track,
                    "method": method,
                    "nominal_mass": mass,
                }
                common_cases.append(case)
                (branch / "cases" / case["case_id"]).mkdir()
                cases.append(
                    {
                        **case,
                        "atoms": atoms,
                        "mass": mass,
                        "branch": "common",
                        "directory": branch.relative_to(run).as_posix(),
                    }
                )
        write_json(branch / "cases.json", common_cases)
        native_branch = directory / "native"
        native_branch.mkdir()
        (native_branch / "inputs").mkdir()
        (native_branch / "preprocess").mkdir()
        (native_branch / "cases").mkdir()
        for name in (
            "source_atoms.npz",
            "target_atoms.npz",
            "source_counts.npz",
            "target_counts.npz",
        ):
            shutil.copyfile(branch / "inputs" / name, native_branch / "inputs" / name)
        native_cfg = read_json(ROOT / cfg["native_config"])
        native_cfg.update(
            atoms=atoms,
            tracks=tracks,
            baseline_run=branch.relative_to(ROOT).as_posix(),
            stop_rule=cfg["stop_rule"],
            historical_control=cfg["native_control"],
        )
        write_json(native_branch / "effective_config.json", native_cfg)
        if atoms == 300:
            prepare_native_control(native_branch, branch, native_cfg)
        else:
            before = native.launch_stage(native_branch, "preprocess", cfg["worker_timeout_seconds"])
            if not native.stage_allowed(native_branch / "preprocess", before):
                raise RuntimeError("Native preprocessing failed; preserve the stage without retry.")
        native_cases = []
        for track, mass in tracks.items():
            case = {
                "case_id": f"{track}_paste2_native_model",
                "track": track,
                "method": "paste2_native_model",
                "nominal_mass": mass,
            }
            native_cases.append(case)
            (native_branch / "cases" / case["case_id"]).mkdir()
            cases.append(
                {
                    **case,
                    "atoms": atoms,
                    "mass": mass,
                    "branch": "native",
                    "directory": native_branch.relative_to(run).as_posix(),
                }
            )
        write_json(native_branch / "cases.json", native_cases)
        print(json.dumps({"prepared_atoms": atoms, "mass_levels": cfg["masses"]}), flush=True)
    if len(cases) != 63:
        raise ValueError("The frozen 3x3x7 batch must contain 63 configurations.")
    write_json(run / "cases.json", cases)
    return cases


def execute(run: Path, case: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Run one fixed solver case once or bind an unchanged historical control."""
    branch = run / case["directory"]
    directory = branch / "cases" / case["case_id"]
    if case["atoms"] == 300 and case["mass"] in (0.75, 1.0):
        parent = cfg["native_control"] if case["branch"] == "native" else cfg["common_control"]
        outcome = copy_case(ROOT / parent / "cases" / case["case_id"], directory)
    elif case["branch"] == "native":
        outcome = native.launch_stage(branch, case["case_id"], cfg["worker_timeout_seconds"])
    else:
        outcome = common.execute_case(branch, case, cfg["worker_timeout_seconds"])
    status = common.terminal_status(directory, outcome)
    return {**case, "supervisor": outcome, "execution": status["execution"]}


def evaluate(run: Path, cfg: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Read old development references only after all new fitting products are sealed."""
    freeze = read_json(run / "plans_frozen.json")
    for name, expected in freeze.items():
        if sha256(run / name) != expected:
            raise ValueError("Pre-evaluation product changed: " + name)
    reference = ROOT / cfg["reference_run"]
    reference_path = reference / "per_annotation_errors.csv"
    if sha256(reference_path) != read_json(reference / "sha256_manifest.json")[reference_path.name]:
        raise ValueError("Original development reference changed.")
    with reference_path.open(encoding="utf-8", newline="") as stream:
        points = sorted(
            (r for r in csv.DictReader(stream) if r["model"] == "identity"),
            key=lambda r: int(r["annotation_index"]),
        )
    if [int(row["annotation_index"]) for row in points] != list(range(13)):
        raise ValueError("The same 13 references must remain in their original order.")
    source = np.array([[float(p["source_x"]), float(p["source_y"])] for p in points])
    target = np.array([[float(p["target_x"]), float(p["target_y"])] for p in points])
    frames = read_json(reference / "input_bindings.json")
    diagonals = [frames[side]["native_frame_diagonal"] for side in ("source", "target")]
    records, individual = [], []
    for case in cases:
        row = {key: case[key] for key in ("atoms", "mass", "method", "execution", "directory")}
        row["reused_historical_case"] = "reuse" in case["supervisor"]
        if case["execution"] != "PASS":
            records.append(row)
            continue
        branch = run / case["directory"]
        directory = branch / "cases" / case["case_id"]
        with np.load(branch / "inputs/common_inputs.npz", allow_pickle=False) as raw:
            x, y, a, b, dx, dy, expression = (
                raw[key]
                for key in (
                    "source_coordinates",
                    "target_coordinates",
                    "a",
                    "b",
                    "dx",
                    "dy",
                    "expression",
                )
            )
        with np.load(directory / "plans.npz", allow_pickle=False) as raw:
            plan = raw["selected"]
        mass = case["mass"]
        residual = max(
            abs(float(plan.sum()) - mass),
            float(-plan.min()),
            float(np.max(plan.sum(1) - a)),
            float(np.max(plan.sum(0) - b)),
        )
        if not np.isfinite(plan).all() or residual > cfg["feasibility_tolerance"]:
            raise ValueError("Selected saved plan violates feasibility.")
        result = read_json(directory / "result.json")
        contraction = (
            plan.sum(1) @ (dx * dx) @ plan.sum(1)
            + plan.sum(0) @ (dy * dy) @ plan.sum(0)
            - 2 * np.sum((dx @ plan @ dy.T) * plan)
        )
        alpha = result["alpha"] if "alpha" in result else 0.1
        objective = (
            (1 - alpha) * np.sum(expression * plan) + alpha * contraction
            if case["branch"] == "native"
            else (1 - alpha) * np.sum(expression * plan) / mass + alpha * contraction / mass**2
        )
        objective_error = abs(float(objective) - result["objective"])
        if objective_error > 1e-9 * max(1.0, abs(result["objective"])):
            raise ValueError(
                "Independent objective contraction disagrees with the saved selection."
            )
        row.update(
            feasibility_violation=residual,
            objective_check_error=objective_error,
            objective=result["objective"],
            chosenstart=result.get("chosenstart"),
            selected_kind=result.get("chosen_incumbent_type"),
            native_success_count=result.get("native_success_count"),
            stationarity_pass=result.get("stationarity_pass"),
            fw_gap=result.get("fw_gap"),
            optimization_status=result.get("optimization_status"),
        )
        for direction, args in (
            ("forward", (x, y, a, plan, source, target, diagonals[1])),
            ("reverse", (y, x, b, plan.T, target, source, diagonals[0])),
        ):
            scored = evaluate_landmarks(*args, row_mass_atol=cfg["row_mass_atol"])
            row[direction + "_errors"] = [r["error_target_diagonal"] for r in scored["rows"]]
            row[direction + "_all_reference_loss"] = scored["summary"][
                "all_reference_mean_unit_abstention_loss"
            ]
            row["covered_" + direction] = scored["summary"]["covered_reference_count"]
            for item in scored["rows"]:
                individual.append(
                    {
                        "atoms": case["atoms"],
                        "mass": mass,
                        "method": case["method"],
                        "direction": direction,
                        **item,
                    }
                )
        records.append(row)
    summary = summarize_grid(records, cfg["methods"], cfg["rank_tolerance"])
    old = read_json(ROOT / cfg["historical_audit"])
    checks = []
    for previous in old["selected"]:
        mass = 0.75 if previous["track"] == "supplied_075" else 1.0
        actual = next(
            r
            for r in records
            if r["atoms"] == 300 and r["mass"] == mass and r["method"] == previous["method"]
        )
        for key in ("common_forward_mean", "common_bidirectional_mean"):
            difference = abs(actual[key] - previous[key])
            if difference > cfg["historical_control_tolerance"]:
                raise ValueError("Historical 300-atom score control differs.")
            checks.append(
                {"method": previous["method"], "mass": mass, "field": key, "difference": difference}
            )
    write_json(run / "historical_control_checks.json", checks)
    write_json(run / "sensitivity_results.json", summary)
    write_csv(run / "case_scores.csv", records)
    write_csv(run / "per_reference_scores.csv", individual)
    write_json(
        run / "evaluation_bindings.json",
        {
            "reference": reference_path.relative_to(ROOT).as_posix(),
            "sha256": sha256(reference_path),
            "role": "Previously used development references",
            "source_frame_diagonal": diagonals[0],
            "target_frame_diagonal": diagonals[1],
        },
    )
    return summary


def main() -> None:
    """Execute the frozen offline batch and retain every planned outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research") or not (run / "run_metadata.json").exists():
        raise ValueError("Use a new allocated project research directory.")
    if (run / "effective_config.json").exists():
        raise ValueError("Refuse to overwrite or refit an existing sensitivity batch.")
    logging.basicConfig(
        filename=run / "execution.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )
    cfg = read_json(CONFIG)
    write_json(run / "effective_config.json", cfg)
    sources = [
        Path(__file__),
        CONFIG,
        run / "protocol.md",
        run / "preexecution_review.md",
        ROOT / "code/scripts/Start-Research.ps1",
        ROOT / "code/scripts/project_runtime.py",
        Path(common.__file__),
        Path(native.__file__),
        ROOT / cfg["common_config"],
        ROOT / cfg["native_config"],
        ROOT / "code/scripts/run_research.py",
    ]
    sources.extend(
        ROOT / "code/src/paper2_alignment" / (name + ".py")
        for name in (
            "merfish_spatial_atoms",
            "weighted_baseline_transport",
            "native_paste2_pipeline",
            "transport_landmark_evaluation",
            "mass_aggregation_summary",
            "p11_baselines",
            "local_geometry_ot/__init__",
        )
    )
    write_json(
        run / "source_binding.json",
        {path.relative_to(ROOT).as_posix(): sha256(path) for path in sources},
    )
    with ZipFile(run / "source_snapshot.zip", "x", ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.relative_to(ROOT).as_posix())
    write_json(
        run / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "POT")},
            "thread_limit_per_worker": 2,
            "workers": cfg["workers"],
        },
    )
    started = time.perf_counter()
    try:
        with ResourceMonitor() as monitor:
            for control in (cfg["common_control"], cfg["native_control"]):
                for name, expected in read_json(ROOT / control / "plans_frozen.json").items():
                    if sha256(ROOT / control / name) != expected:
                        raise ValueError("Historical frozen control changed.")
            jobs = prepare(run, cfg)
            outcomes = []
            with ThreadPoolExecutor(max_workers=cfg["workers"]) as executor:
                futures = [executor.submit(execute, run, case, cfg) for case in jobs]
                for future in as_completed(futures):
                    record = future.result()
                    outcomes.append(record)
                    print(
                        json.dumps(
                            {
                                "completed": len(outcomes),
                                "of": len(jobs),
                                "atoms": record["atoms"],
                                "case": record["case_id"],
                                "execution": record["execution"],
                            }
                        ),
                        flush=True,
                    )
            outcomes.sort(
                key=lambda row: (row["atoms"], row["mass"], cfg["methods"].index(row["method"]))
            )
            write_json(run / "terminal_cases.json", outcomes)
            frozen_paths = [p for p in (run / "representations").rglob("*") if p.is_file()]
            frozen_paths += [
                run / name
                for name in (
                    "effective_config.json",
                    "cases.json",
                    "terminal_cases.json",
                    "source_binding.json",
                    "source_snapshot.zip",
                )
            ]
            write_json(
                run / "plans_frozen.json",
                {p.relative_to(run).as_posix(): sha256(p) for p in sorted(frozen_paths)},
            )
            results = evaluate(run, cfg, outcomes)
        write_json(
            run / "resources.json",
            {**monitor.report(), "wall_seconds": time.perf_counter() - started},
        )
        write_json(
            run / "status.json",
            {
                "execution": "COMPLETE",
                "planned_configurations": len(jobs),
                "new_case_fits": sum("reuse" not in r["supervisor"] for r in outcomes),
                "reused_selected_cases": sum("reuse" in r["supervisor"] for r in outcomes),
                "feasible_scored_configurations": sum(
                    "forward_errors" in r for r in results["records"]
                ),
                "complete_grid_settings": sum(r["complete"] for r in results["settings"]),
                "independent_natural_validation": False,
                "global_optimum_certified": False,
            },
        )
    except Exception as error:
        logging.exception("Frozen sensitivity batch stopped; no retry or result replacement")
        write_json(run / "failure.json", {"type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
