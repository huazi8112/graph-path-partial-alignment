"""Run one frozen300-atom complete weighted-transport baseline batch, offline."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from scipy.sparse import load_npz, save_npz  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.merfish_spatial_atoms import atom_costs, build_spatial_atoms  # noqa: E402
from paper2_alignment.transport_landmark_evaluation import evaluate_landmarks  # noqa: E402
from paper2_alignment.weighted_baseline_transport import (  # noqa: E402
    fit_weighted_baseline,
    partial_transport,
)
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/merfish_complete_baselines_v1.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    def convert(item: Any) -> Any:
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Unsupported metadata type: {type(item).__name__}")

    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False, default=convert)
        stream.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def prepare_inputs(run: Path, cfg: dict[str, Any]) -> None:
    """Coarsen admitted observations and form all starts without reference values."""
    directory = run / "inputs"
    directory.mkdir()
    initials = run / "initializations"
    initials.mkdir()
    frame = ROOT / cfg["frame_run"]
    source_run = ROOT / cfg["input_run"]
    prior_manifest = read_json(frame / "sha256_manifest.json")
    dependencies = (
        "status.json",
        "coordinate_bridge.json",
        "input_bindings.json",
        "fixed_maps.json",
    )
    bindings = {}
    for name in dependencies:
        path = frame / name
        if sha256(path) != prior_manifest[name]:
            raise ValueError("Previously frozen frame dependency changed: " + name)
        bindings[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}
    if read_json(frame / "status.json")["coordinate_bridge"] != "PASS":
        raise ValueError("A previously completed native-frame bridge is required.")
    old_bindings = read_json(frame / "input_bindings.json")
    roles = read_json(source_run / "input_admission_config.json")
    admitted_manifest = read_json(source_run / "sha256_manifest.json")
    if (
        sha256(source_run / "input_admission_config.json")
        != admitted_manifest["input_admission_config.json"]
    ):
        raise ValueError("Previously admitted input roles changed.")
    feature_path = source_run / "validated_inputs/feature_ids.npz"
    if sha256(feature_path) != admitted_manifest["validated_inputs/feature_ids.npz"]:
        raise ValueError("Previously admitted gene identities changed.")
    with np.load(feature_path, allow_pickle=False) as features:
        genes = features["genes"]
    if len(genes) != cfg["genes"] or genes.tolist() != roles["gene_columns"]:
        raise ValueError("Require all483 admitted gene IDs in the original order.")
    bindings["feature_ids"] = {
        "path": feature_path.relative_to(ROOT).as_posix(),
        "sha256": sha256(feature_path),
    }
    atoms = {}
    diagnostics = {}
    for item in roles["table_roles"]:
        side, sample = item["side"], item["sample"]
        for suffix, key in (("rows", "row_metadata"), ("gene_counts", "gene_counts")):
            path = source_run / f"validated_inputs/{sample}_{suffix}.npz"
            identity = old_bindings[f"{side}_{key}"]
            if (
                path.relative_to(ROOT).as_posix() != identity["path"]
                or sha256(path) != identity["sha256"]
            ):
                raise ValueError("Original coordinate/count input identity changed.")
            bindings[f"{side}_{suffix}"] = identity
        with np.load(
            source_run / f"validated_inputs/{sample}_rows.npz", allow_pickle=False
        ) as rows:
            positions = rows["coordinates"]
        counts = load_npz(source_run / f"validated_inputs/{sample}_gene_counts.npz")
        section = build_spatial_atoms(positions, counts, cfg["atoms"])
        atoms[side] = section
        save_npz(directory / f"{side}_counts.npz", section.counts)
        np.savez_compressed(
            directory / f"{side}_atoms.npz",
            coordinates=section.coordinates,
            capacities=section.capacities,
            cluster_ids=section.cluster_ids,
            anchor_rows=section.anchor_rows,
            gene_ids=genes,
        )
        diagnostics[side] = section.diagnostics
        logging.info("PHASE1 %s all cells/genes coarsened to %d weighted atoms", side, cfg["atoms"])
    expression, dx, dy, costs = atom_costs(atoms["source"], atoms["target"])
    write_json(directory / "coarsening_diagnostics.json", diagnostics)
    write_json(directory / "cost_diagnostics.json", costs)
    np.savez_compressed(
        directory / "common_inputs.npz",
        expression=expression,
        dx=dx,
        dy=dy,
        source_coordinates=atoms["source"].coordinates,
        target_coordinates=atoms["target"].coordinates,
        a=atoms["source"].capacities,
        b=atoms["target"].capacities,
        gene_ids=genes,
    )
    maps = {row["map_id"]: row for row in read_json(frame / "fixed_maps.json")}
    # Coordinates and old image-fit matrices only; no structural reference here.
    geometry_costs = {}
    for key, map_id in zip(("geometry_positive", "geometry_negative"), cfg["geometry_start_maps"]):
        mapping = maps[map_id]
        mapped = atoms["source"].coordinates @ np.array(mapping["A"]).T + np.array(mapping["b"])
        geometry_costs[key] = cdist(mapped, atoms["target"].coordinates, metric="sqeuclidean")
        geometry_costs[key] /= max(1.0, float(np.max(geometry_costs[key])))
    random_cost = np.random.default_rng(cfg["random_seed"]).random(expression.shape)
    np.savez_compressed(
        directory / "initialization_costs.npz", **geometry_costs, random_ot=random_cost
    )
    a, b = atoms["source"].capacities, atoms["target"].capacities
    for track, nominal in cfg["tracks"].items():
        mass = min(nominal, float(a.sum()), float(b.sum()))
        if nominal - mass > 1e-12:
            raise ValueError("Nominal mass cannot be made feasible by numerical rounding alone.")
        starts = {"product": mass * np.outer(a, b) / (a.sum() * b.sum())}
        certificates = {}
        for name, cost in {
            "expression_ot": expression,
            **geometry_costs,
            "random_ot": random_cost,
        }.items():
            result = partial_transport(cost, a, b, mass, ROOT, cfg)
            starts[name] = result.pop("plan")
            certificates[name] = result
        if list(starts) != cfg["starts"]:
            raise ValueError("Initialization order differs from the frozen protocol.")
        np.savez_compressed(initials / f"{track}.npz", **starts)
        if any(not np.isfinite(value).all() or np.any(value < 0) for value in starts.values()):
            raise ValueError(
                "A common initial has nonfinite or negative mass; no clipping allowed."
            )
        write_json(
            initials / f"{track}.json",
            {"nominal_mass": nominal, "effective_mass": mass, "certificates": certificates},
        )
    reference_run = ROOT / cfg["reference_run"]
    reference_binding_path = reference_run / "input_bindings.json"
    reference_binding = read_json(reference_binding_path)
    bindings["reference_frame_metadata"] = {
        "path": reference_binding_path.relative_to(ROOT).as_posix(),
        "sha256": sha256(reference_binding_path),
    }
    write_json(run / "input_bindings.json", bindings)
    write_json(
        run / "frame_metadata.json",
        {"target_diagonal": reference_binding["target"]["native_frame_diagonal"]},
    )


def worker(run: Path, case_id: str) -> int:
    cfg = read_json(run / "effective_config.json")
    case = next(row for row in read_json(run / "cases.json") if row["case_id"] == case_id)
    directory = run / "cases" / case_id
    started = time.perf_counter()
    try:
        with np.load(run / "inputs/common_inputs.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in ("expression", "dx", "dy", "a", "b")}
        with np.load(run / f"initializations/{case['track']}.npz", allow_pickle=False) as data:
            starts = {name: data[name] for name in cfg["starts"]}
        with ResourceMonitor() as monitor:
            result = fit_weighted_baseline(
                case["method"],
                arrays["expression"],
                arrays["dx"],
                arrays["dy"],
                arrays["a"],
                arrays["b"],
                case["nominal_mass"],
                starts,
                cfg,
                ROOT,
            )
        plan = result.pop("plan")
        native = result.pop("native_plans", {})
        np.savez_compressed(
            directory / "plans.npz",
            selected=plan,
            **{f"native_{name}": value for name, value in native.items()},
        )
        if not np.isfinite(plan).all() or np.any(plan < 0):
            raise ValueError(
                "Selected plan has nonfinite or negative mass; preserved without clipping."
            )
        write_json(directory / "result.json", result)
        write_json(
            directory / "resources.json",
            {
                "seconds": time.perf_counter() - started,
                "sampled_peak_rss_mib": monitor.peak / 2**20,
            },
        )
        write_json(
            directory / "status.json",
            {"execution": "PASS", "case_id": case_id, "scientific_validation": False},
        )
        return 0
    except Exception as error:
        write_json(
            directory / "failure.json", {"error": str(error), "traceback": traceback.format_exc()}
        )
        write_json(
            directory / "status.json",
            {"execution": "FAIL", "case_id": case_id, "error": str(error)},
        )
        return 1


def execute_case(run: Path, case: dict[str, Any], timeout: float) -> dict[str, Any]:
    directory = run / "cases" / case["case_id"]
    started = time.perf_counter()
    process: subprocess.Popen[bytes] | None = None
    returncode: int | None = None
    timed_out = False
    failure = None
    try:
        with (directory / "worker.log").open("xb") as stream:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--run-directory",
                    str(run),
                    "--worker",
                    case["case_id"],
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = process.wait()
                timed_out = True
    except (OSError, subprocess.SubprocessError) as error:
        failure = f"{type(error).__name__}: {error}"
        if process is not None:
            if process.poll() is None:
                process.kill()
            returncode = process.wait()
    record = {
        **case,
        "returncode": returncode,
        "timed_out": timed_out,
        "supervisor_error": failure,
        "seconds": time.perf_counter() - started,
    }
    write_json(directory / "supervisor.json", record)
    print(
        json.dumps(
            {"terminal_case": case["case_id"], "returncode": returncode, "timed_out": timed_out}
        ),
        flush=True,
    )
    return record


def terminal_status(directory: Path, supervisor: dict[str, Any]) -> dict[str, Any]:
    """A saved PASS is insufficient without a successful observed process exit."""
    status_path = directory / "status.json"
    try:
        status = read_json(status_path)
    except (OSError, ValueError) as error:
        status = {"execution": "MISSING_OR_INVALID", "error": str(error)}
    if supervisor["timed_out"]:
        return {"execution": "TIMEOUT", "error": "Frozen worker time budget exceeded"}
    if supervisor["returncode"] != 0 or supervisor.get("supervisor_error"):
        return {
            "execution": "FAIL",
            "worker_execution": status.get("execution"),
            "error": supervisor.get("supervisor_error")
            or status.get("error")
            or "Nonzero worker exit",
        }
    return status


def evaluate_saved_plans(run: Path) -> None:
    """Validate the all-plan freeze, then and only then read reference values."""
    frozen = read_json(run / "plans_frozen.json")
    if not {"plan_catalog.json", "cases.json", "effective_config.json"}.issubset(frozen):
        raise ValueError("Complete plan catalog/config freeze required before references.")
    if any(sha256(run / name) != value for name, value in frozen.items()):
        raise ValueError("A frozen pre-evaluation product changed.")
    cfg = read_json(run / "effective_config.json")
    prior = ROOT / cfg["reference_run"]
    reference_file = prior / "per_annotation_errors.csv"
    if sha256(reference_file) != read_json(prior / "sha256_manifest.json")[reference_file.name]:
        raise ValueError("Archived reference-coordinate identity changed.")
    with reference_file.open(encoding="utf-8", newline="") as stream:
        references = [row for row in csv.DictReader(stream) if row["model"] == "identity"]
    references.sort(key=lambda row: int(row["annotation_index"]))
    if [int(row["annotation_index"]) for row in references] != list(range(13)):
        raise ValueError("Require all13 original ordered development references.")
    source_reference = np.array(
        [[float(row["source_x"]), float(row["source_y"])] for row in references]
    )
    target_reference = np.array(
        [[float(row["target_x"]), float(row["target_y"])] for row in references]
    )
    with np.load(run / "inputs/common_inputs.npz", allow_pickle=False) as data:
        x, y, a = data["source_coordinates"], data["target_coordinates"], data["a"]
    diagonal = read_json(run / "frame_metadata.json")["target_diagonal"]
    summary_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    for item in read_json(run / "plan_catalog.json"):
        with np.load(run / item["path"], allow_pickle=False) as data:
            plan = data[item["key"]]
        evaluated = evaluate_landmarks(
            x, y, a, plan, source_reference, target_reference, diagonal, cfg["row_mass_atol"]
        )
        identity = {key: item[key] for key in ("plan_id", "kind", "track", "method", "case_id")}
        summary_rows.append({**identity, **evaluated["summary"]})
        point_rows.extend({**identity, **row} for row in evaluated["rows"])
    write_csv(run / "landmark_summary.csv", summary_rows)
    write_csv(run / "per_landmark_results.csv", point_rows)
    write_json(run / "landmark_results.json", {"summaries": summary_rows, "queries": point_rows})
    tie_rows = []
    for case in read_json(run / "cases.json"):
        tied = [
            row
            for row in summary_rows
            if row["case_id"] == case["case_id"] and row["kind"] == "tied"
        ]
        if tied:
            values = [row["all_reference_mean_unit_abstention_loss"] for row in tied]
            tie_rows.append(
                {
                    "case_id": case["case_id"],
                    "track": case["track"],
                    "method": case["method"],
                    "tied_record_count": len(tied),
                    "first_record_unit_abstention_loss": values[0],
                    "best_record_unit_abstention_loss": min(values),
                    "worst_record_unit_abstention_loss": max(values),
                    "record_average_unit_abstention_loss": float(np.mean(values)),
                }
            )
    if tie_rows:
        write_csv(run / "tie_evaluation_summary.csv", tie_rows)
    write_json(
        run / "evaluation_bindings.json",
        {
            "path": reference_file.relative_to(ROOT).as_posix(),
            "sha256": sha256(reference_file),
            "role": (
                "All13 already-observed development structural references; "
                "not point identities or biological replication"
            ),
        },
    )
    identity_errors = np.linalg.norm(source_reference - target_reference, axis=1) / diagonal
    write_json(
        run / "identity_reference.json",
        {
            "mean_error_target_diagonal": float(identity_errors.mean()),
            "errors_target_diagonal": identity_errors,
            "role": (
                "Unbudgeted raw-coordinate reference only; not an eligible transport competitor"
            ),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--worker", default="")
    args = parser.parse_args()
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research"):
        raise ValueError("Baseline artifacts must stay in the selected project research directory.")
    if args.worker:
        return worker(run, args.worker)
    if (
        not run.is_relative_to(ROOT / "runs/research")
        or not (run / "run_metadata.json").exists()
        or (run / "effective_config.json").exists()
    ):
        raise ValueError("Use a fresh allocated complete-baseline run; no overwriting.")
    logging.basicConfig(
        filename=run / "execution.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )
    started = time.perf_counter()
    try:
        cfg = read_json(CONFIG)
        write_json(run / "effective_config.json", cfg)
        sources = [
            Path(__file__),
            CONFIG,
            run / "protocol.md",
            run / "preexecution_review.md",
            ROOT / "code/scripts/Start-Research.ps1",
            ROOT / "code/scripts/project_runtime.py",
            ROOT / "code/scripts/run_research.py",
            ROOT / "code/src/paper2_alignment/p11_baselines.py",
        ]
        for stem in (
            "merfish_spatial_atoms",
            "weighted_baseline_transport",
            "transport_landmark_evaluation",
        ):
            sources.extend(
                [ROOT / f"code/src/paper2_alignment/{stem}.py", ROOT / f"code/tests/test_{stem}.py"]
            )
        sources.append(ROOT / "code/tests/test_merfish_complete_runner.py")
        write_json(
            run / "source_binding.json",
            {path.relative_to(ROOT).as_posix(): sha256(path) for path in sources},
        )
        with zipfile.ZipFile(run / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, path.relative_to(ROOT).as_posix())
        write_json(
            run / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": version("numpy"),
                "scipy": version("scipy"),
            },
        )
        with ResourceMonitor() as monitor:
            prepare_inputs(run, cfg)
            (run / "cases").mkdir()
            cases = [
                {
                    "case_id": f"{track}_{method}",
                    "track": track,
                    "method": method,
                    "nominal_mass": mass,
                }
                for track, mass in cfg["tracks"].items()
                for method in cfg["methods"]
            ]
            write_json(run / "cases.json", cases)
            for case in cases:
                (run / "cases" / case["case_id"]).mkdir()
            logging.info("PHASE2 launch all12 frozen complete baseline cases; no reference read")
            with ThreadPoolExecutor(max_workers=cfg["workers"]) as executor:
                futures = [
                    executor.submit(execute_case, run, case, cfg["worker_timeout_seconds"])
                    for case in cases
                ]
                supervisors = [future.result() for future in as_completed(futures)]
            write_json(run / "terminal_cases.json", supervisors)
            supervisor_by_id = {item["case_id"]: item for item in supervisors}
            catalog = []
            case_rows = []
            for track in cfg["tracks"]:
                for name in cfg["starts"]:
                    catalog.append(
                        {
                            "plan_id": f"{track}_initial_{name}",
                            "kind": "initial",
                            "track": track,
                            "method": name,
                            "case_id": None,
                            "path": f"initializations/{track}.npz",
                            "key": name,
                        }
                    )
            for case in cases:
                directory = run / "cases" / case["case_id"]
                status = terminal_status(directory, supervisor_by_id[case["case_id"]])
                if status["execution"] == "PASS":
                    catalog.append(
                        {
                            "plan_id": case["case_id"],
                            "kind": "selected",
                            "track": case["track"],
                            "method": case["method"],
                            "case_id": case["case_id"],
                            "path": f"cases/{case['case_id']}/plans.npz",
                            "key": "selected",
                        }
                    )
                    result = read_json(directory / "result.json")
                    for tied in result["tied_incumbents"]:
                        kind, start = tied["kind"], tied["start"]
                        catalog.append(
                            {
                                "plan_id": f"{case['case_id']}_tied_{kind}_{start}",
                                "kind": "tied",
                                "track": case["track"],
                                "method": case["method"],
                                "case_id": case["case_id"],
                                "path": (
                                    f"initializations/{case['track']}.npz"
                                    if kind == "initial"
                                    else f"cases/{case['case_id']}/plans.npz"
                                ),
                                "key": start if kind == "initial" else "native_" + start,
                            }
                        )
                    resources = read_json(directory / "resources.json")
                    keep = {
                        key: value
                        for key, value in result.items()
                        if isinstance(value, (str, float, int, bool)) or value is None
                    }
                    case_rows.append({**case, "execution": "PASS", **keep, **resources})
                else:
                    case_rows.append(
                        {
                            **case,
                            "execution": status["execution"],
                            "error": status.get("error", "See supervisor/worker log"),
                        }
                    )
            write_csv(run / "case_results.csv", case_rows)
            write_json(run / "plan_catalog.json", catalog)
            freeze_files = [
                p
                for folder in ("inputs", "initializations", "cases")
                for p in (run / folder).rglob("*")
                if p.is_file()
            ]
            freeze_files.extend(
                run / name
                for name in (
                    "effective_config.json",
                    "source_binding.json",
                    "source_snapshot.zip",
                    "input_bindings.json",
                    "frame_metadata.json",
                    "cases.json",
                    "terminal_cases.json",
                    "case_results.csv",
                    "plan_catalog.json",
                )
            )
            write_json(
                run / "plans_frozen.json",
                {path.relative_to(run).as_posix(): sha256(path) for path in freeze_files},
            )
            logging.info(
                "PHASE3 all workers terminal and all plans/statuses hashed "
                "before13-reference coordinates"
            )
            evaluate_saved_plans(run)
            logging.info(
                "PHASE4 evaluated frozen regional queries; "
                "no coordinate refits or objective changes"
            )
        execution = (
            "PASS" if all(row["execution"] == "PASS" for row in case_rows) else "PARTIAL_EXECUTION"
        )
        write_json(
            run / "resources.json",
            {
                "seconds": time.perf_counter() - started,
                "parent_sampled_peak_rss_mib": monitor.peak / 2**20,
                "note": "Worker peaks are separate, parent peak is not total process-tree peak",
            },
        )
        write_json(
            run / "status.json",
            {
                "execution": execution,
                "new_algorithm_approved": False,
                "independent_validation": False,
                "historical_outputs_changed": False,
            },
        )
        write_json(
            run / "sha256_manifest.json",
            {
                path.relative_to(run).as_posix(): sha256(path)
                for path in sorted(run.rglob("*"))
                if path.is_file()
            },
        )
        print(
            json.dumps({"run": run.name, "execution": execution, "new_algorithm_approved": False}),
            flush=True,
        )
        return 0
    except Exception as error:
        logging.exception("Complete baseline batch stopped")
        write_json(run / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        write_json(
            run / "status.json",
            {"execution": "FAIL", "error": str(error), "new_algorithm_approved": False},
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
