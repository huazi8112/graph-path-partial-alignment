"""Sequential P07 end-to-end dispatcher: tiny fixture, or resource-gated sealed real inputs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
import psutil  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.p07_baselines import (  # noqa: E402
    execute_arm,
    geometry_files,
    load_graph,
    save_array,
    save_json,
)
from paper2_alignment.p07_contracts import (  # noqa: E402
    PredictionPair,
    PredictionView,
    immutable,
    load_prediction,
    save_prediction,
)
from paper2_alignment.p07_evaluation import (  # noqa: E402
    EvaluationMap,
    evaluate_plan,
    path_diagnostic,
    save_evaluation,
)
from paper2_alignment.p07_execution import (  # noqa: E402
    execution_plan,
    guarded_process,
    reserve_job,
    resource_budget,
    resource_gate,
)
from paper2_alignment.p07_inputs import RawSlice, make_fixture_pair  # noqa: E402
from paper2_alignment.p07_prediction import gw_score  # noqa: E402


def verify_bundle(bundle: Path, fixture: bool = False) -> None:
    """Verify every sealed artifact; fixtures cannot masquerade as real mother inputs."""
    if not bundle.is_relative_to(ROOT / "runs/research"):
        raise ValueError("Bundle outside the selected research runs.")
    seal = json.loads((bundle / "seal_manifest.json").read_text(encoding="utf-8"))
    if fixture != (seal.get("kind") == "synthetic_fixture"):
        raise ValueError("Fixture and real execution scopes disagree.")
    for name, digest in seal["files"].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or sha256(path) != digest:
            raise ValueError("Input seal mismatch.")
    if not fixture:
        for key in ("protocol", "source_manifest"):
            if sha256(ROOT / seal[key]) != seal[key + "_sha256"]:
                raise ValueError("Frozen protocol/source identity changed.")


def make_fixture(run: Path) -> Path:
    """One predetermined 55-node synthetic grid; never reads a real/reserved dataset."""
    bundle = run / "bundle"
    bundle.mkdir(exist_ok=False)
    (bundle / "public").mkdir()
    (bundle / "private").mkdir()
    row, col = np.indices((7, 8))
    col, row = col.ravel()[1:], row.ravel()[1:]
    ids = np.arange(len(row))
    counts = np.c_[1 + ids % 5, 1 + (2 * ids) % 7, 2 + ids % 3, 1 + ids % 11]
    raw = RawSlice(
        csr_matrix(counts),
        ("gene_z", "gene_a", "gene_c", "gene_d"),
        ("z", "a", "c", "d"),
        tuple(f"fixture_{i}" for i in ids),
        np.c_[3.0 * col, 3.0 * row],
        col,
        np.ones(len(ids), dtype=np.int64),
        "fixture",
        {},
    )
    for case in ("complete", "partial"):
        pair, private = make_fixture_pair(raw, complete=case == "complete")
        save_prediction(pair, bundle / "public" / (case + ".npz"))
        save_evaluation(private, bundle / "private" / (case + ".json"))
    files = {p.relative_to(bundle).as_posix(): sha256(p) for p in bundle.rglob("*") if p.is_file()}
    save_json(bundle / "seal_manifest.json", {"kind": "synthetic_fixture", "files": files})
    return bundle


def mapping(path: Path) -> EvaluationMap:
    """Private evaluator only; loaded after ordinary outputs have been sealed."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return EvaluationMap(
        tuple(data["source_barcodes"]),
        tuple(data["target_barcodes"]),
        immutable(np.asarray(data["source_parent_xy"], dtype=float)),
        immutable(np.asarray(data["target_parent_xy"], dtype=float)),
        tuple(data["source_parent_rows"]),
        tuple(data["target_parent_rows"]),
    )


def take_view(view: PredictionView, indices: np.ndarray) -> PredictionView:
    """Evaluator-only oracle restriction, explicitly creating a privileged input."""
    return PredictionView(
        immutable(view.features[indices]),
        immutable(view.coordinates[indices]),
        immutable(view.capacities[indices]),
        immutable(np.arange(len(indices), dtype=np.int64)),
    )


def induced_paths(geometry: Path, indices: np.ndarray) -> np.ndarray:
    """Evaluator-only edge deletion; preserve inf for disconnected pairs, never fill paths."""
    from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]

    graph = load_graph(geometry)
    inverse = np.full(graph.node_count, -1, dtype=np.int64)
    inverse[indices] = np.arange(len(indices))
    keep = (inverse[graph.first] >= 0) & (inverse[graph.second] >= 0)
    first, second = inverse[graph.first[keep]], inverse[graph.second[keep]]
    weights = graph.weights[keep]
    adjacency = csr_matrix(
        (np.r_[weights, weights], (np.r_[first, second], np.r_[second, first])),
        shape=(len(indices), len(indices)),
    )
    return np.asarray(dijkstra(adjacency, directed=False), dtype=np.float64)


def oracle_inputs(
    pair: PredictionPair, private: EvaluationMap, geometry: Path, output: Path
) -> dict[str, Any]:
    """Keep a single saved graph; deletion only, no rebuilt shared kNN or support guessing."""
    pairs = np.asarray(private.true_pairs(), dtype=np.int64)
    ix, iy = np.sort(pairs[:, 0]), np.sort(pairs[:, 1])
    restricted = replace(pair, source=take_view(pair.source, ix), target=take_view(pair.target, iy))
    # Keep the original scalar mass; never clip it to disguise a capacity mismatch.
    restricted.validate()
    output.mkdir(parents=True, exist_ok=False)
    save_prediction(restricted, output / "oracle.npz")
    reduced_map = EvaluationMap(
        tuple(private.source_barcodes[i] for i in ix),
        tuple(private.target_barcodes[i] for i in iy),
        immutable(private.source_parent_xy[ix]),
        immutable(private.target_parent_xy[iy]),
        tuple(private.source_parent_rows[i] for i in ix),
        tuple(private.target_parent_rows[i] for i in iy),
    )
    save_evaluation(reduced_map, output / "evaluation.json")
    diag: dict[str, Any] = {}
    aligned_full = []
    aligned_shared = []
    for side, indices in (("source", ix), ("target", iy)):
        full = np.load(geometry / (side + "_distance.npy"), allow_pickle=False)[
            np.ix_(indices, indices)
        ]
        shared = induced_paths(geometry / (side + "_edges.npz"), indices)
        for branch, distances in (("full", full), ("induced", shared)):
            destination = output / branch
            destination.mkdir(exist_ok=True)
            save_array(destination / (side + "_distance.npy"), distances)
        upper = np.triu_indices(len(indices), 1)
        finite = np.isfinite(shared[upper]) & np.isfinite(full[upper])
        shared_values, full_values = shared[upper][finite], full[upper][finite]
        difference = shared_values - full_values
        tolerance = 1e-10 * np.maximum(1.0, np.maximum(np.abs(shared_values), np.abs(full_values)))
        if np.any(difference < -tolerance):
            raise ValueError("Induced-path monotonicity failed.")
        cost_change = shared_values**2 - full_values**2
        diag[side] = {
            "pairs": len(difference),
            "total_pairs": len(finite),
            "coverage": float(np.mean(finite)),
            "disconnected_fraction": float(np.mean(~np.isfinite(shared[upper]))),
            "shortened_fraction": (
                float(np.mean(difference > tolerance)) if len(difference) else None
            ),
            "distance_max": float(difference.max()) if len(difference) else None,
            "distance_median": float(np.median(difference)) if len(difference) else None,
            "distance_rms": float(np.sqrt(np.mean(difference**2))) if len(difference) else None,
            "cost_max": float(cost_change.max()) if len(difference) else None,
            "cost_rms": float(np.sqrt(np.mean(cost_change**2))) if len(difference) else None,
        }
        order = {node: i for i, node in enumerate(indices)}
        identity_order = np.asarray(
            [order[node] for node in pairs[:, 0 if side == "source" else 1]]
        )
        aligned_full.append(full[np.ix_(identity_order, identity_order)] ** 2)
        aligned_shared.append(shared[np.ix_(identity_order, identity_order)] ** 2)
    diag["H1b"] = path_diagnostic(
        aligned_full[0], aligned_shared[0], aligned_full[1], aligned_shared[1]
    )
    edge_maps = []
    for side, column in (("source", 0), ("target", 1)):
        graph = load_graph(geometry / (side + "_edges.npz"))
        inverse = {node: i for i, node in enumerate(pairs[:, column])}
        edges = {
            (min(inverse[a], inverse[b]), max(inverse[a], inverse[b])): float(w)
            for a, b, w in zip(graph.first, graph.second, graph.weights)
            if a in inverse and b in inverse
        }
        edge_maps.append(edges)
    ex, ey = edge_maps
    common = ex.keys() & ey.keys()
    diag["shared_adjacency"] = {
        "source_edges": len(ex),
        "target_edges": len(ey),
        "symmetric_difference": len(ex.keys() ^ ey.keys()),
        "max_common_weight_error": max((abs(ex[e] - ey[e]) for e in common), default=None),
        "single_path_causal_attribution": (
            "HOLD" if ex.keys() != ey.keys() else "NOT_ESTABLISHED_BY_EQUAL_ADJACENCY_ALONE"
        ),
    }
    save_json(output / "path_diagnostic.json", diag)
    return diag


def evaluate_outputs(
    run: Path, bundle: Path, records: list[dict[str, Any]], scope: str
) -> dict[str, Any]:
    """Read private maps only after validating the immutable ordinary-output manifest."""
    manifest = json.loads((run / "ordinary_manifest.json").read_text())
    for relative, digest in manifest["files"].items():
        if sha256(run / relative) != digest:
            raise ValueError("Ordinary prediction outputs changed before evaluation.")
    rows = []
    for record in records:
        row = dict(record)
        path = run / "predictions" / record["job_id"] / "plan.npy"
        if path.is_file() and record["execution_status"] == "PASS":
            pair = load_prediction(bundle / "public" / (record["case"] + ".npz"))
            private = mapping(bundle / "private" / (record["case"] + ".json"))
            plan = np.load(path, allow_pickle=False)
            row["metrics"] = evaluate_plan(plan, pair, private)
            if record["arm"] in {"B3", "B4", "B5", "B6"}:
                directory = path.parent
                cx, cy = [
                    np.load(directory / name, allow_pickle=False) for name in ("C1.npy", "C2.npy")
                ]
                reference = np.zeros_like(plan)
                for i, j in private.true_pairs():
                    reference[i, j] = pair.source.capacities[i]
                row["true_reference_objective"] = gw_score(cx, cy, reference, pair.mass)
                row["output_objective"] = gw_score(cx, cy, plan, pair.mass)
                row["delta_preference"] = row["output_objective"] - row["true_reference_objective"]
        rows.append(row)
    result = {"scope": scope, "ordinary": rows, "oracle": [], "global_optimum_certified": False}
    return result


def pipeline(run: Path, bundle: Path, fixture: bool) -> dict[str, Any]:
    """Sequential fixed work order with prelaunch resources, total wall time and snapshots."""
    verify_bundle(bundle, fixture)
    started = time.monotonic()
    scope = "synthetic_fixture" if fixture else "mouse_same_slice_development"
    python = Path(sys.executable)
    records: list[dict[str, Any]] = []
    geometry_cache: dict[tuple[str, str], tuple[Path, str]] = {}
    (run / "predictions").mkdir(exist_ok=False)
    source_files = list((ROOT / "code/src/paper2_alignment").glob("p07_*.py")) + [
        Path(__file__),
        ROOT / "code/scripts/project_runtime.py",
    ]
    save_json(
        run / "source_binding.json",
        {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_files},
    )
    with zipfile.ZipFile(run / "source_snapshot.zip", "x") as archive:
        for path in source_files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    save_json(
        run / "execution_spec.json",
        {
            "scope": scope,
            "jobs": execution_plan(),
            "total_seconds": 10800,
            "bundle": bundle.relative_to(ROOT).as_posix(),
            "bundle_sha256": sha256(bundle / "seal_manifest.json"),
        },
    )
    preflight = {}
    for case in ("complete", "partial"):
        pair = load_prediction(bundle / "public" / (case + ".npz"))
        budget = resource_budget(
            len(pair.source.node_index), len(pair.target.node_index), len(pair.gene_ids)
        )
        if fixture and max(budget["source_nodes"], budget["target_nodes"]) > 64:
            raise ValueError("Fixture bypass limited to at most 64 synthetic nodes.")
        available = psutil.virtual_memory().available
        preflight[case] = {
            "budget": budget,
            "available_ram": available,
            "gate": resource_gate(budget, available),
        }
    save_json(run / "preflight.json", preflight)
    if not fixture and any(item["gate"]["status"] != "PASS" for item in preflight.values()):
        result = {
            "status": "HOLD",
            "reason": "RESOURCE_GATE",
            "scope": scope,
            "formal_solves": 0,
            "ordinary": [],
        }
        save_json(run / "pipeline_result.json", result)
        return result

    def launch(task: str, destination: Path, arguments: list[str], timeout: int) -> dict[str, Any]:
        remaining = 10800 - (time.monotonic() - started)
        if remaining <= 0:
            return {"status": "FAIL", "reason": "TOTAL_TIME_LIMIT"}
        command = [
            str(python),
            "-B",
            str(Path(__file__)),
            "--worker",
            task,
            "--output",
            str(destination),
        ] + arguments
        return guarded_process(
            command, run / "processes" / destination.name, seconds=min(timeout, remaining)
        )

    for job in execution_plan()[:14]:
        case, arm, identifier = job["case"], job["arm"], job["job_id"]
        pair = load_prediction(bundle / "public" / (case + ".npz"))
        if not fixture:
            gate = resource_gate(preflight[case]["budget"], psutil.virtual_memory().available)
            if gate["status"] != "PASS":
                records.append({**job, "execution_status": "HOLD", "reason": "LIVE_RESOURCE_GATE"})
                continue
        reserve_job(run / "ledger", identifier)
        arguments = ["--input", str(bundle / job["input"]), "--arm", arm]
        status = "PASS"
        if arm in {"B4", "B5", "B6"}:
            mode = {"B4": "ambient", "B5": "feature_spatial", "B6": "feature_knn"}[arm]
            key = (case, mode)
            if key not in geometry_cache:
                target = run / "geometry" / (case + "_" + mode)
                child = launch(
                    "graph",
                    target,
                    ["--input", str(bundle / job["input"]), "--graph-mode", mode],
                    300,
                )
                geometry_cache[key] = (target, child["status"])
            target, status = geometry_cache[key]
            arguments += ["--geometry", str(target)]
        destination = run / "predictions" / identifier
        if status == "PASS":
            child = launch("solve", destination, arguments, 600)
            status = child["status"]
        row = {"job_id": identifier, "case": case, "arm": arm, "execution_status": status}
        if (destination / "result.json").is_file():
            returned = json.loads((destination / "result.json").read_text())
            row["solver_status"] = returned.get("status")
            row["warnings"] = returned.get("warnings", [])
        records.append(row)
    ordinary_files = [
        p
        for directory in (run / "predictions", run / "geometry", run / "ledger")
        if directory.exists()
        for p in directory.rglob("*")
        if p.is_file()
    ]
    save_json(
        run / "ordinary_manifest.json",
        {
            "files": {p.relative_to(run).as_posix(): sha256(p) for p in ordinary_files},
            "jobs": records,
        },
    )
    evaluated = evaluate_outputs(run, bundle, records, scope)
    if (run / "geometry/partial_feature_spatial/target_distance.npy").is_file():
        pair = load_prediction(bundle / "public/partial.npz")
        private = mapping(bundle / "private/partial.json")
        try:
            oracle_root = run / "private_oracle"
            diag = oracle_inputs(
                pair, private, run / "geometry/partial_feature_spatial", oracle_root
            )
            evaluated["path_diagnostic"] = diag
            for job, branch in zip(execution_plan()[14:], ("full", "induced")):
                if (
                    not fixture
                    and resource_gate(
                        preflight["partial"]["budget"], psutil.virtual_memory().available
                    )["status"]
                    != "PASS"
                ):
                    evaluated["oracle"].append(
                        {"arm": job["arm"], "execution_status": "HOLD_RESOURCE"}
                    )
                    continue
                reserve_job(run / "ledger", job["job_id"], ordinary_sealed=True)
                target = run / "oracle_predictions" / job["job_id"]
                child = launch(
                    "solve",
                    target,
                    [
                        "--input",
                        str(oracle_root / "oracle.npz"),
                        "--arm",
                        job["arm"],
                        "--geometry",
                        str(oracle_root / branch),
                    ],
                    600,
                )
                row = {"arm": job["arm"], "execution_status": child["status"], "oracle": True}
                if child["status"] == "PASS":
                    restricted = load_prediction(oracle_root / "oracle.npz")
                    row["metrics"] = evaluate_plan(
                        np.load(target / "plan.npy", allow_pickle=False),
                        restricted,
                        mapping(oracle_root / "evaluation.json"),
                    )
                    row["metrics"].pop("support_ap", None)
                    row["metrics"].pop("source_ap", None)
                    row["metrics"].pop("target_ap", None)
                evaluated["oracle"].append(row)
        except Exception as error:
            evaluated["path_diagnostic"] = {
                "status": "HOLD",
                "error": str(error),
                "type": type(error).__name__,
            }
    save_json(run / "evaluation.json", evaluated)
    with (run / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        columns = [
            "case",
            "arm",
            "execution_status",
            "solver_status",
            "support_ap",
            "identity_mass",
            "displacement_spacing",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in evaluated["ordinary"]:
            writer.writerow(
                {key: row.get("metrics", {}).get(key, row.get(key, "")) for key in columns}
            )
    passed = all(
        row["execution_status"] == "PASS" and "metrics" in row for row in evaluated["ordinary"]
    )
    oracle_passed = len(evaluated["oracle"]) == 2 and all(
        row["execution_status"] == "PASS" for row in evaluated["oracle"]
    )
    result = {
        "status": "PASS" if passed and oracle_passed else "HOLD",
        "scope": scope,
        "ordinary_slots": len(records),
        "ordinary_pipeline_pass": passed,
        "oracle_pipeline_pass": oracle_passed,
        "reserved_solve_slots": len(list((run / "ledger").glob("*.json"))),
        "wall_seconds": time.monotonic() - started,
        "oracle_statuses": evaluated["oracle"],
        "scientific_generalization": False,
    }
    save_json(run / "pipeline_result.json", result)
    return result


def install_input_guard(input_path: Path, output: Path, geometry: Path | None) -> list[str]:
    """Record and restrict worker data-file opens; this is not an OS sandbox guarantee."""
    opened: list[str] = []

    def audit_hook(event: str, arguments: tuple[Any, ...]) -> None:
        if event != "open" or not arguments or not isinstance(arguments[0], (str, bytes)):
            return
        path = Path(
            arguments[0].decode() if isinstance(arguments[0], bytes) else arguments[0]
        ).resolve()
        if path.is_relative_to(ROOT / "data"):
            raise PermissionError("Predictor workers cannot open original data.")
        if path.is_relative_to(ROOT / "runs"):
            allowed = (
                path == input_path
                or path.is_relative_to(output)
                or (geometry is not None and path.is_relative_to(geometry))
            )
            if not allowed:
                raise PermissionError("Worker attempted an unapproved research-data file.")
            opened.append(path.relative_to(ROOT).as_posix())

    sys.addaudithook(audit_hook)
    return opened


def main() -> int:
    """Workers receive public inputs; private access stays in coordinator evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fixture", "real"))
    parser.add_argument("--worker", choices=("graph", "solve"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--graph-mode")
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--supervise", action="store_true")
    args = parser.parse_args()
    if args.supervise:
        if args.worker or args.mode is None:
            raise ValueError("Supervision requires a fixture/real coordinator mode.")
        label = (
            "p07_mouse_baseline_fixture"
            if args.mode == "fixture"
            else "p07_mouse_baseline_diagnostic"
        )
        supervised_run = new_artifact_directory(ROOT, "research", label)
        command = [
            sys.executable,
            "-B",
            str(Path(__file__)),
            "--mode",
            args.mode,
            "--output",
            str(supervised_run),
        ]
        if args.bundle:
            command += ["--bundle", str(args.bundle)]
        if args.acceptance:
            command += ["--acceptance", str(args.acceptance)]
        monitored = guarded_process(command, supervised_run / "supervision", seconds=10800)
        print(
            json.dumps(
                {"run": supervised_run.relative_to(ROOT).as_posix(), "supervision": monitored}
            ),
            flush=True,
        )
        return 0 if monitored["status"] == "PASS" else 2
    if args.worker:
        if args.input is None or args.output is None:
            raise ValueError("Worker requires explicit input and output.")
        destination = args.output.resolve()
        input_path = args.input.resolve()
        if not all(p.is_relative_to(ROOT / "runs/research") for p in (destination, input_path)):
            raise ValueError("Worker I/O must remain within project research runs.")
        if args.arm not in {"O-full", "O-induced"} and input_path.parent.name != "public":
            raise ValueError("Ordinary workers can open only public prediction bundles.")
        if destination.exists():
            raise FileExistsError("Existing worker outputs are protected.")
        geometry = args.geometry.resolve() if args.geometry else None
        if geometry is not None and not geometry.is_relative_to(ROOT / "runs/research"):
            raise ValueError("Geometry outside selected research runs.")
        if (
            args.arm not in {"O-full", "O-induced"}
            and geometry is not None
            and "private_oracle" in geometry.parts
        ):
            raise ValueError("Ordinary workers cannot use oracle geometry.")
        opened = install_input_guard(input_path, destination, geometry)
        try:
            pair = load_prediction(input_path)
            if args.worker == "graph":
                result = geometry_files(pair, args.graph_mode, destination)
                save_json(destination / "result.json", result)
            else:
                execute_arm(pair, args.arm, destination, ROOT, geometry)
        except Exception as error:
            destination.mkdir(parents=True, exist_ok=True)
            save_json(
                destination / "failure.json",
                {
                    "status": "FAILED_EXCEPTION",
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
            raise
        finally:
            if destination.is_dir():
                save_json(
                    destination / "file_access.json",
                    {
                        "scope": "worker_data_open_events",
                        "oracle": args.arm in {"O-full", "O-induced"},
                        "opened": opened,
                    },
                )
        return 0
    if args.mode is None:
        raise ValueError("Explicit fixture or real scope required.")
    if args.mode == "real":
        if args.acceptance is None:
            raise ValueError("Real dispatch requires an explicit accepted fixture run.")
        accepted = args.acceptance.resolve()
        if not accepted.is_relative_to(ROOT / "runs/research"):
            raise ValueError("Acceptance must be a project research run.")
        status = json.loads((accepted / "pipeline_result.json").read_text())
        if (
            status.get("status") != "PASS"
            or status.get("scope") != "synthetic_fixture"
            or status.get("reserved_solve_slots") != 16
        ):
            raise ValueError("Full tiny fixture has not passed all sixteen solve slots.")
        for relative, digest in json.loads((accepted / "source_binding.json").read_text()).items():
            if sha256(ROOT / relative) != digest:
                raise ValueError("Implementation changed after fixture acceptance.")
        if args.bundle is None:
            raise ValueError("Real dispatch requires an explicit sealed input bundle.")
    run = (
        args.output.resolve()
        if args.output
        else new_artifact_directory(
            ROOT,
            "research",
            (
                "p07_mouse_baseline_fixture"
                if args.mode == "fixture"
                else "p07_mouse_baseline_diagnostic"
            ),
        )
    )
    if run.parent != ROOT / "runs/research" or not (run / "run_metadata.json").is_file():
        raise ValueError("Use an exclusively allocated project research run.")
    bundle = make_fixture(run) if args.mode == "fixture" else args.bundle.resolve()
    result = pipeline(run, bundle, args.mode == "fixture")
    print(json.dumps({"run": run.relative_to(ROOT).as_posix(), **result}), flush=True)
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
