"""Run one fixed seven-configuration extension on the sealed 768-endpoint panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, TypeAlias, cast
from zipfile import ZIP_DEFLATED, ZipFile

from project_runtime import prepare_runtime, project_root, sha256
from public_input_provenance import provider_files

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.dlpfc_inputs import read_metadata, selected_counts  # noqa: E402
from paper2_alignment.native_paste2_pipeline import (  # noqa: E402
    fit_native_paste2,
    prepare_native_representation,
)
from paper2_alignment.natural_pair_inputs import array_coordinates  # noqa: E402
from paper2_alignment.weighted_baseline_transport import (  # noqa: E402
    fit_weighted_baseline,
    partial_transport,
)
from run_merfish_complete_baselines import write_csv, write_json  # noqa: E402
from run_mosta_path_diagnostic import common_starts, loss_gradient, solve_branch  # noqa: E402
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/endpoint_full_baselines_v1.json"
LOG = logging.getLogger(__name__)
Array: TypeAlias = NDArray[np.float64]


def read(path: Path) -> Any:
    """Read a local stage record; callers check its fingerprint before fitting."""
    return json.loads(path.read_text(encoding="utf-8"))


def seal(paths: list[Path], root: Path) -> dict[str, str]:
    """Bind each existing stage artifact to an explicit relative path and SHA-256."""
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths)}


def identity_mass(plan: Array, source_ids: NDArray[Any], target_ids: NDArray[Any]) -> float:
    """Score transported identity mass; IDs are evaluator-only same-section parent rows.

    The denominator is the complete positive transported mass, including wrong matches.
    IDs must be unique and follow the coupling's source-row/target-column order.
    """
    if (
        plan.shape != (len(source_ids), len(target_ids))
        or len(np.unique(source_ids)) != len(source_ids)
        or len(np.unique(target_ids)) != len(target_ids)
        or not np.isfinite(plan).all()
        or np.any(plan < 0)
        or plan.sum() <= 0
    ):
        raise ValueError("Invalid identity-scoring arrays")
    return float(plan[np.equal.outer(source_ids, target_ids)].sum() / plan.sum())


def expression_cost(counts_x: Array, counts_y: Array) -> Array:
    """Squared Hellinger cost on selected integer-count compositions, in [0,1]."""
    if (
        any(
            x.ndim != 2 or not np.isfinite(x).all() or np.any(x < 0) or np.any(x.sum(1) <= 0)
            for x in (counts_x, counts_y)
        )
        or counts_x.shape[1] != counts_y.shape[1]
    ):
        raise ValueError("Require aligned nonnegative counts with positive libraries")
    left = np.sqrt(counts_x / counts_x.sum(1)[:, None])
    right = np.sqrt(counts_y / counts_y.sum(1)[:, None])
    return np.clip(1 - left @ right.T, 0, 1)


def prepare(run: Path, resource_root: Path | None = None) -> None:
    """Freeze observation-only inputs using public H5 from an optional separate root.

    The source package contains the prepared graph/endpoint inputs and receives
    new outputs. ``resource_root`` contains the public manifest's raw paths; no
    provider file is copied or modified. Its default preserves co-located inputs.
    """
    cfg = read(CONFIG)
    resources = resource_root.resolve() if resource_root is not None else ROOT
    write_json(run / "config.json", cfg)
    prior = ROOT / cfg["input_run"]
    for name in ("input_seal.json", "reference_seal.json"):
        for relative, expected in read(prior / name).items():
            if sha256(ROOT / relative) != expected:
                raise ValueError("Frozen endpoint artifact changed: " + relative)
    (run / "inputs").mkdir()
    (run / "reference").mkdir()
    (run / "cases").mkdir()
    bindings: dict[str, Any] = {}
    with ResourceMonitor() as monitor:
        for section, entry in cfg["sections"].items():
            case = f"{section}_{cfg['nodes_per_side']}"
            graph_path = (
                ROOT / f"runs/quality/bioinformatics_phase1_001/sealed_graphs/{section}.npz"
            )
            if sha256(graph_path) != read(prior / "config.json")["sections"][section]["sha256"]:
                raise ValueError("Sealed native graph changed")
            with np.load(graph_path, allow_pickle=False) as raw:
                xy = raw["xy"].copy()
                graph = csr_matrix(
                    (raw["weights"], raw["indices"], raw["indptr"]), shape=(len(xy), len(xy))
                )
            with np.load(prior / "reference" / f"{case}.npz", allow_pickle=False) as raw:
                left, right = raw["source_rows"].copy(), raw["target_rows"].copy()
            with np.load(prior / "case_inputs" / f"{case}.npz", allow_pickle=False) as raw:
                arrays = {k: raw[k].copy() for k in raw.files}
            # Exact coordinate tuples bind graph rows to unique original H5 rows, rather
            # than assuming the graph's filtered order equals the original H5 order.
            relative_h5 = entry["raw_directory"] + f"/{section}_preprocessed.h5"
            provider_files(ROOT, resources, "dlpfc", [relative_h5])
            h5 = resources / relative_h5
            meta = read_metadata(h5, section)
            all_xy = array_coordinates(meta.array_coordinates)
            lookup = {tuple(row): index for index, row in enumerate(all_xy)}
            if len(lookup) != len(all_xy):
                raise ValueError("Original coordinates do not uniquely identify rows")
            original_rows = np.asarray([lookup[tuple(row)] for row in xy], dtype=np.int64)
            np.testing.assert_array_equal(all_xy[original_rows], xy)
            if not meta.eligible[original_rows].all():
                raise ValueError("Graph contains rows outside frozen count eligibility")
            cx = selected_counts(meta, original_rows[left]).toarray()
            cy = selected_counts(meta, original_rows[right]).toarray()
            log_x = np.log1p(cx * (10000 / cx.sum(1))[:, None])
            variance = log_x.var(0)
            genes = np.asarray(meta.gene_ids)
            eligible = np.flatnonzero(variance > 0)
            order = np.lexsort((genes[eligible], -variance[eligible]))
            selected = eligible[order[: cfg["genes"]]]
            if len(selected) != cfg["genes"]:
                raise ValueError("Insufficient positive-variance input genes")
            counts_x, counts_y = cx[:, selected], cy[:, selected]
            arrays.update(
                expression=expression_cost(counts_x, counts_y),
                source_counts=counts_x,
                target_counts=counts_y,
                source_xy=xy[left],
                target_xy=xy[right],
                genes=genes[selected],
            )
            direct = cdist(xy[left], xy[left])
            nonzero = np.flatnonzero(direct.ravel() > 0)
            scale = float(direct.ravel()[nonzero[0]] / arrays["source_e"].ravel()[nonzero[0]])
            target_p = dijkstra(graph, directed=False, indices=right)[:, right] / scale
            arrays["target_p"] = np.minimum(target_p, target_p.T)
            np.testing.assert_allclose(arrays["source_e"], direct / scale, atol=1e-12)
            np.savez_compressed(run / "inputs" / f"{case}.npz", **arrays)
            np.savez_compressed(
                run / "reference" / f"{case}.npz", source_ids=left, target_ids=right
            )
            bindings[case] = {
                "donor": entry["donor"],
                "graph_sha256": sha256(graph_path),
                "raw_counts_sha256": sha256(h5),
                "native_graph_rows": len(xy),
                "source_original_row_sha256": hashlib.sha256(
                    original_rows[left].tobytes()
                ).hexdigest(),
                "target_original_row_sha256": hashlib.sha256(
                    original_rows[right].tobytes()
                ).hexdigest(),
                "gene_order_sha256": hashlib.sha256(
                    "\n".join(genes[selected]).encode()
                ).hexdigest(),
                "coordinate_join_exact": True,
                "distance_scale": scale,
                "prior_input_sha256": sha256(prior / "case_inputs" / f"{case}.npz"),
            }
    write_json(run / "preparation_resources.json", monitor.report())
    write_json(run / "input_binding.json", bindings)
    sources = [
        CONFIG,
        ROOT / "code/configs/data_sources.json",
        Path(__file__),
        ROOT / "code/scripts/public_input_provenance.py",
        ROOT / "code/scripts/run_mosta_path_diagnostic.py",
        ROOT / "code/src/paper2_alignment/weighted_baseline_transport.py",
        ROOT / "code/src/paper2_alignment/native_paste2_pipeline.py",
        ROOT / "code/src/paper2_alignment/p11_baselines.py",
        ROOT / "code/src/paper2_alignment/dlpfc_inputs.py",
        ROOT / "code/src/paper2_alignment/natural_pair_inputs.py",
        ROOT / "code/src/paper2_alignment/p07_gw_budget.py",
    ]
    with ZipFile(run / "source_snapshot.zip", "x", ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.relative_to(ROOT).as_posix())
    write_json(run / "source_binding.json", seal(sources, ROOT))
    write_json(
        run / "input_seal.json",
        seal(
            [
                run / "config.json",
                run / "input_binding.json",
                run / "source_binding.json",
                run / "source_snapshot.zip",
                *list((run / "inputs").glob("*.npz")),
            ],
            run,
        ),
    )
    write_json(run / "reference_seal.json", seal(list((run / "reference").glob("*.npz")), run))
    write_json(
        run / "environment.json",
        {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "runtime": "Existing project Python 3.10, two BLAS threads",
            "hdf5_reader": "Reused existing intake-compatible dependency path; no installation",
        },
    )


def fit(run: Path, case: str, method: str) -> None:
    """Prediction worker: read sealed anonymous inputs and retain all initial/native plans."""
    for relative, expected in read(run / "input_seal.json").items():
        if sha256(run / relative) != expected:
            raise ValueError("Prediction input seal mismatch")
    for relative, expected in read(run / "source_binding.json").items():
        if sha256(ROOT / relative) != expected:
            raise ValueError("Frozen implementation changed")
    cfg = read(run / "config.json")
    directory = run / "cases" / f"{case}_{method}"
    with np.load(run / "inputs" / f"{case}.npz", allow_pickle=False) as raw:
        data = {k: raw[k].copy() for k in raw.files}
    n, mass = cfg["nodes_per_side"], cfg["transport_mass"]
    capacity = np.full(n, 1 / n)
    starts = {f"start_{i}": p for i, p in enumerate(common_starts(n, mass, cfg, 0))}
    arrays = {"initial_" + key: value for key, value in starts.items()}
    begin = perf_counter()
    with ResourceMonitor() as monitor:
        if method.endswith("graph_gw") or method == "euclidean_gw":
            domain = {"ambient_graph_gw": "p", "restricted_graph_gw": "s", "euclidean_gw": "e"}[
                method
            ]
            left, right = data["source_" + domain], data["target_" + domain]
            native, entries = solve_branch(left, right, list(starts.values()), cfg)
            candidates = [
                (key, "initial", plan, loss_gradient(left, right, plan, mass)[0])
                for key, plan in starts.items()
            ]
            candidates += [
                (f"start_{i}", "native", plan, entry["loss"])
                for i, (plan, entry) in enumerate(zip(native, entries))
            ]
            arrays.update({f"native_start_{i}": p for i, p in enumerate(native)})
            best = min(candidates, key=lambda x: x[3])
            result = {
                "objective": best[3],
                "chosenstart": best[0],
                "chosen_incumbent_type": best[1],
                "native_success_count": len(native),
                "starts": entries,
                "objective_units": "mass-normalized squared distortion",
            }
            arrays["selected"] = best[2]
        elif method in ("expression_ot", "distance_signature_ss"):
            cost = (
                data["expression"]
                if method == "expression_ot"
                else cdist(
                    np.sort(data["source_s"], axis=1),
                    np.sort(data["target_s"], axis=1),
                    "sqeuclidean",
                )
                / n
            )
            result = partial_transport(cost, capacity, capacity, mass, ROOT, cfg)
            arrays["selected"] = cast(Array, result.pop("plan"))
            result.update(native_success_count=1, chosen_incumbent_type="native")
        elif method == "partial_fgw_050":
            result = fit_weighted_baseline(
                method,
                data["expression"],
                data["source_e"],
                data["target_e"],
                capacity,
                capacity,
                mass,
                starts,
                cfg,
                ROOT,
            )
            arrays["selected"] = cast(Array, result.pop("plan"))
            native_plans = cast(dict[str, Array], result.pop("native_plans"))
            arrays.update({"native_" + k: v for k, v in native_plans.items()})
        elif method == "paste2_native":
            preprocessing = perf_counter()
            native_data = prepare_native_representation(
                csr_matrix(data["source_counts"]),
                csr_matrix(data["target_counts"]),
                data["source_xy"],
                data["target_xy"],
                tuple(map(str, data["genes"])),
                ROOT,
                cfg,
                a=capacity,
                b=capacity,
            )
            matrices = {key: native_data.pop(key) for key in ("M", "Dx", "Dy")}
            np.savez_compressed(directory / "native_representation.npz", **matrices)
            write_json(
                directory / "native_preprocessing.json",
                {"seconds": perf_counter() - preprocessing, "metadata": native_data},
            )
            result = fit_native_paste2(
                matrices["M"],
                matrices["Dx"],
                matrices["Dy"],
                capacity,
                capacity,
                mass,
                starts,
                ROOT,
                cfg,
            )
            arrays["selected"] = cast(Array, result.pop("plan"))
            native_plans = cast(dict[str, Array], result.pop("native_plans"))
            arrays.update({"native_" + k: v for k, v in native_plans.items()})
        else:
            raise ValueError("Unregistered comparator")
    np.savez_compressed(directory / "plans.npz", **arrays)
    write_json(directory / "diagnostics.json", result)
    write_json(
        directory / "resources.json",
        {**monitor.report(), "end_to_end_seconds": perf_counter() - begin},
    )


def execute(run: Path) -> None:
    """Execute the fixed batch sequentially in separate workers, then seal before scoring."""
    cfg = read(run / "config.json")
    rows = []
    for section in cfg["sections"]:
        case = f"{section}_{cfg['nodes_per_side']}"
        for method in cfg["methods"]:
            directory = run / "cases" / f"{case}_{method}"
            directory.mkdir(exist_ok=False)
            with (directory / "worker.log").open("xb") as log:
                begin = perf_counter()
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__)),
                        "--run-directory",
                        str(run),
                        "--mode",
                        "worker",
                        "--case",
                        case,
                        "--method",
                        method,
                    ],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    code = process.wait(timeout=cfg["worker_timeout_seconds"])
                    timed_out = False
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait()
                    timed_out = True
            row = {
                "case": case,
                "method": method,
                "returncode": code,
                "timed_out": timed_out,
                "seconds": perf_counter() - begin,
                "status": "RETURNED" if code == 0 else "FAILED",
            }
            write_json(directory / "terminal.json", row)
            rows.append(row)
            LOG.info("%s %s %s %.1fs", case, method, row["status"], row["seconds"])
    write_json(run / "prediction_seal.json", seal(list((run / "cases").rglob("*.*")), run))
    write_json(run / "terminal_slots.json", rows)


def score(run: Path) -> None:
    """Score sealed plans without changing selection, using evaluator-only parent IDs."""
    for name in ("prediction_seal.json", "reference_seal.json"):
        for relative, expected in read(run / name).items():
            if sha256(run / relative) != expected:
                raise ValueError("Scoring seal mismatch")
    cfg = read(run / "config.json")
    rows = []
    for section, entry in cfg["sections"].items():
        case = f"{section}_{cfg['nodes_per_side']}"
        with np.load(run / "reference" / f"{case}.npz", allow_pickle=False) as raw:
            source_ids, target_ids = raw["source_ids"], raw["target_ids"]
        with np.load(run / "inputs" / f"{case}.npz", allow_pickle=False) as raw:
            source_xy, target_xy = raw["source_xy"], raw["target_xy"]
        for method in cfg["methods"]:
            directory = run / "cases" / f"{case}_{method}"
            terminal = read(directory / "terminal.json")
            row = {
                "case": case,
                "donor": entry["donor"],
                "method": method,
                "n": cfg["nodes_per_side"],
                "status": terminal["status"],
            }
            if terminal["status"] == "RETURNED":
                with np.load(directory / "plans.npz", allow_pickle=False) as raw:
                    plan = raw["selected"]
                    all_scores = {
                        k: identity_mass(raw[k], source_ids, target_ids) for k in raw.files
                    }
                diagnostics = read(directory / "diagnostics.json")
                received = plan.sum(0)
                known = np.isin(target_ids, source_ids)
                covered = received > 1e-12
                eligible = known & covered
                prediction = np.full_like(target_xy, np.nan)
                prediction[covered] = (plan.T @ source_xy)[covered] / received[covered, None]
                error = np.linalg.norm(prediction[eligible] - target_xy[eligible], axis=1)
                row.update(
                    identity_mass=identity_mass(plan, source_ids, target_ids),
                    covered_receivers=int(covered.sum()),
                    known_receivers=int(known.sum()),
                    covered_known_receivers=int(eligible.sum()),
                    known_barycentre_mean_error=float(error.mean()) if len(error) else None,
                    native_success_count=diagnostics["native_success_count"],
                    chosen_incumbent_type=diagnostics["chosen_incumbent_type"],
                    **read(directory / "resources.json"),
                )
                residual = max(
                    abs(float(plan.sum()) - 0.75),
                    float(np.maximum(plan.sum(0) - 1 / len(plan), 0).max()),
                    float(np.maximum(plan.sum(1) - 1 / len(plan), 0).max()),
                )
                if residual > cfg["feasibility_tolerance"]:
                    raise ValueError("Independent feasibility check failed")
                row["feasibility_residual"] = residual
                write_json(
                    directory / "evaluation.json",
                    {
                        "all_plan_identity_mass": all_scores,
                        "selected_metrics": row,
                        "covered_known_target_indices": np.flatnonzero(eligible),
                        "known_errors": error,
                    },
                )
            rows.append(row)
    write_csv(run / "comparison.csv", rows)
    write_json(
        run / "summary.json",
        {
            "status": (
                "COMPLETE_WITH_REPORTED_FAILURES"
                if any(x["status"] != "RETURNED" for x in rows)
                else "COMPLETE"
            ),
            "slots": len(rows),
            "returned": sum(x["status"] == "RETURNED" for x in rows),
            "new_independent_natural_pairs": 0,
            "known_identity_control_only": True,
            "no_global_convergence_or_natural_accuracy_certification": True,
        },
    )


def main() -> None:
    """Prepare, execute or score the authorized fixed batch; never overwrite an old stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path)
    parser.add_argument("--mode", choices=["prepare", "run", "worker", "score"], required=True)
    parser.add_argument("--case")
    parser.add_argument("--method")
    args = parser.parse_args()
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research") or not (run / "run_metadata.json").is_file():
        raise ValueError("Use a project-runtime allocated research directory")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.mode == "prepare":
        prepare(run, args.resource_root)
    elif args.mode == "run":
        execute(run)
    elif args.mode == "score":
        score(run)
    else:
        fit(run, args.case, args.method)


if __name__ == "__main__":
    main()
