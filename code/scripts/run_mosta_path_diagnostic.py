"""Run the frozen coordinate-only fixed-mass diagnostic on the natural MOSTA pair."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import itertools
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any, TypeAlias

from project_runtime import new_artifact_directory, prepare_runtime, project_root, sha256
from public_input_provenance import (
    checked_path,
    provider_files,
    verify_source_contract,
    write_public_protocol,
)
from workflow_initialization import seal_directory

ROOT = project_root()
CONFIG = ROOT / "code/configs/mosta_path_diagnostic_v1.json"
H5_VALIDATOR = ROOT / "code/scripts/frozen/mosta_input_intake/verify_mosta_inputs.py"
BRANCHES = ("ambient", "restricted", "euclidean")
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
import ot  # type: ignore[import-untyped]  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import (  # type: ignore[import-untyped]  # noqa
    connected_components,
    dijkstra,
)
from scipy.spatial import cKDTree  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.observed_pgw import feasible  # noqa: E402
from paper2_alignment.p07_gw_budget import inner_emd_budget, recursive_stop_record  # noqa: E402

adjusted_mutual_info_score = importlib.import_module("sklearn.metrics").adjusted_mutual_info_score

Array: TypeAlias = NDArray[np.float64]
Indices: TypeAlias = NDArray[np.int64]


def write_json(path: Path, data: Any) -> None:
    """Write a finite JSON record once."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def knn_graph(xy: Array, k: int) -> Any:
    """Return a sparse symmetric union of directed Euclidean k-NN graphs."""
    if xy.ndim != 2 or len(xy) <= k or k < 1 or not np.isfinite(xy).all():
        raise ValueError("Invalid coordinates or neighbor count.")
    tree = cKDTree(xy)
    radii = tree.query(xy, k=k + 1)[0][:, -1]
    neighborhoods = tree.query_ball_point(xy, np.nextafter(radii, np.inf))
    neighbors = np.empty((len(xy), k), dtype=np.int64)
    for i, index in enumerate(neighborhoods):
        ids = np.asarray(index, dtype=np.int64)
        ids = ids[ids != i]
        squared = ((xy[ids] - xy[i]) ** 2).sum(axis=1)
        if len(ids) < k or np.any(squared == 0):
            raise ValueError("Missing neighbors or duplicate spatial coordinates.")
        neighbors[i] = ids[np.lexsort((ids, squared))[:k]]
    rows, cols = np.repeat(np.arange(len(xy)), k), neighbors.ravel()
    distances = np.linalg.norm(xy[rows] - xy[cols], axis=1)
    graph = csr_matrix((distances, (rows, cols)), shape=(len(xy), len(xy)))
    return graph.maximum(graph.T).tocsr()


def symmetric_metric(matrix: Array) -> Array:
    """Check finiteness and reciprocity before reconciling floating-point order."""
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
        raise ValueError("Selected endpoints have nonfinite or asymmetric distances.")
    return np.minimum(matrix, matrix.T)


def window_matrices(
    xy: Array, graph: Any, axis: int, side: int, config: dict[str, Any]
) -> tuple[Indices, dict[str, Array], dict[str, Any]]:
    """Return the same endpoints and scale for full, restricted and direct distances."""
    cut = float(np.quantile(xy[:, axis], config["window_quantile"]))
    allowed = np.flatnonzero(xy[:, axis] <= cut)
    window_graph = graph[allowed, :][:, allowed]
    _, labels = connected_components(window_graph, directed=False)
    counts = np.bincount(labels)
    largest = int(np.argmax(counts[labels]))
    pool = np.flatnonzero(labels == labels[largest])
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], axis, side]))
    local_ids = np.sort(rng.choice(pool, size=config["endpoints_per_side"], replace=False))
    ids = allowed[local_ids]
    ambient = symmetric_metric(dijkstra(graph, directed=False, indices=ids)[:, ids])
    restricted = symmetric_metric(
        dijkstra(window_graph, directed=False, indices=local_ids)[:, local_ids]
    )
    euclidean = symmetric_metric(cdist(xy[ids], xy[ids]))
    if not np.array_equal(euclidean, cdist(xy[allowed][local_ids], xy[allowed][local_ids])):
        raise ValueError("Coordinate-only control changed during subgraph indexing.")
    i, j = np.triu_indices(len(ids), k=1)
    lengths = ambient[i, j]
    if np.any(lengths <= 0):
        raise ValueError("Distinct endpoints must have positive distances.")
    divisor = float(np.median(lengths))
    changed = (restricted[i, j] - lengths) / divisor
    tolerance = config["path_change_tolerance"]
    if np.any(changed < -tolerance):
        raise ValueError("Restricting a path domain shortened an endpoint distance.")
    geometry = {
        "observed_vertices": len(xy),
        "median_coordinate": cut,
        "window_vertices": len(allowed),
        "component_sizes": sorted(counts.tolist(), reverse=True),
        "largest_component_vertices": len(pool),
        "ambient_median_scale": divisor,
        "distinct_pairs": len(lengths),
        "lengthened_pairs": int(np.sum(changed > tolerance)),
        "max_restricted_to_ambient_ratio": float(np.max(restricted[i, j] / lengths)),
    }
    matrices = dict(zip(BRANCHES, (ambient / divisor, restricted / divisor, euclidean / divisor)))
    return ids, matrices, geometry


def loss_gradient(cx: Array, cy: Array, plan: Array, mass: float) -> tuple[float, Array]:
    """Compute squared distortion divided by mass squared and its full soft gradient."""
    terms = (
        ((cx * cx) @ plan.sum(axis=1))[:, None]
        + ((cy * cy) @ plan.sum(axis=0))[None, :]
        - 2 * (cx @ plan @ cy.T)
    ) / (mass * mass)
    return float(np.sum(plan * terms)), 2 * terms


def first_order_gap(plan: Array, gradient: Array, k: int) -> float:
    """Compute the exact linear-oracle gap up to floating point, with uniform capacities."""
    n = len(plan)
    costs = np.zeros((2 * n - k, 2 * n - k))
    costs[:n, :n] = gradient
    costs[n:, n:] = np.inf
    rows, cols = linear_sum_assignment(costs)
    real = (rows < n) & (cols < n)
    if int(real.sum()) != k:
        raise ValueError("Fixed-cardinality linear oracle returned the wrong number of edges.")
    return float(np.sum(plan * gradient) - gradient[rows[real], cols[real]].sum() / n)


def common_starts(n: int, mass: float, config: dict[str, Any], axis: int) -> list[Array]:
    """Construct one uniform and two seeded index-space starts, without reading a metric."""
    k = round(n * mass)
    if not np.isclose(k, n * mass) or not 0 < k < n:
        raise ValueError("The linear oracle requires an integral unbalanced cardinality.")
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], axis, 2]))
    starts = [np.full((n, n), mass / (n * n))]
    for _ in range(config["random_starts"]):
        plan = np.zeros((n, n))
        plan[rng.permutation(n)[:k], rng.permutation(n)[:k]] = 1 / n
        starts.append(plan)
    return starts


def solve_branch(
    left: Array, right: Array, starts: list[Array], config: dict[str, Any]
) -> tuple[list[Array], list[dict[str, Any]]]:
    """Run POT from identical starts and verify each plan independently."""
    n = len(left)
    m = config["transport_mass"]
    capacity = np.full(n, 1 / n)
    plans, metrics = [], []
    for start in starts:
        if not feasible(start, capacity, capacity, m):
            raise ValueError("Infeasible fixed start.")
        t0 = time.perf_counter()
        inner: list[dict[str, Any]] = []

        def record_inner(_args: Any, _kwargs: Any, returned: Any) -> None:
            extended, status = returned
            inner.append(
                {
                    "result_code": int(status["result_code"]),
                    "warning": status["warning"],
                    "real_mass": float(extended[:n, :n].sum()),
                }
            )

        with (
            warnings.catch_warnings(record=True) as seen,
            inner_emd_budget(ot.optim, config["inner_emd_iterations"], record_inner),
        ):
            warnings.simplefilter("always")
            plan, log = ot.gromov.partial_gromov_wasserstein(
                left,
                right,
                capacity,
                capacity,
                m=m,
                G0=start.copy(),
                loss_fun="square_loss",
                numItermax=config["iterations"],
                symmetric=True,
                nb_dummies=1,
                tol=config["solver_tolerance"],
                warn=True,
                log=True,
            )
        if not feasible(plan, capacity, capacity, m, config["feasibility_tolerance"]):
            raise ValueError("Infeasible POT output.")
        loss, grad = loss_gradient(left, right, plan, m)
        gap = first_order_gap(plan, grad, round(n * m))
        if not np.isclose(loss, float(log["partial_gw_dist"]) / m**2, rtol=1e-8, atol=1e-10):
            raise ValueError("Independent squared-distortion calculation disagrees with POT.")
        if gap < -config["feasibility_tolerance"]:
            raise ValueError("Linear objective was higher at the oracle than at the plan.")
        plans.append(plan)
        metrics.append(
            {
                "loss": loss,
                "mass": float(plan.sum()),
                "first_order_gap": gap,
                "seconds": time.perf_counter() - t0,
                "solver_loss_trace": [float(e) for e in log["loss"]],
                "stopping": recursive_stop_record(
                    [float(e) for e in log["loss"]],
                    config["iterations"],
                    config["solver_tolerance"],
                ),
                "inner": inner,
                "warnings": [str(item.message) for item in seen],
            }
        )
    return plans, metrics


def plan_change(a: Array, b: Array, mass: float) -> dict[str, float]:
    """Normalize both marginal and joint total variation by the fixed mass."""
    delta = a - b
    return {
        "earlier_support_tv": float(np.abs(delta.sum(axis=1)).sum()) / (2 * mass),
        "later_support_tv": float(np.abs(delta.sum(axis=0)).sum()) / (2 * mass),
        "coupling_tv": float(np.abs(delta).sum()) / (2 * mass),
    }


def load_coordinates(source: dict[str, Any], h5: Any, resource_root: Path | None = None) -> Array:
    """Rebind observation order and coordinates to the verified input, before labels are read."""
    path = checked_path(ROOT if resource_root is None else resource_root, source["path"])
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != source["sha256"]:
        raise ValueError(f"Raw sample hash mismatch: {path.name}")
    with h5.h5py.File(path, "r") as handle:
        xy = handle[source["coordinates_key"]][...]
        ids = h5.read_strings(handle[source["obs_index_key"]])
    if h5.ordered_id_sha(ids) != source["ordered_observation_id_sha256"]:
        raise ValueError("Observation order differs from the input intake record.")
    if hashlib.sha256(xy.tobytes(order="C")).hexdigest() != source["coordinate_array_sha256"]:
        raise ValueError("Coordinate array differs from the input intake record.")
    return np.asarray(xy, dtype=np.float64)


def predict(coordinates: list[Array], config: dict[str, Any], output: Path) -> dict[str, Any]:
    """Fit all windows, retaining all plans and evaluations of the fixed objectives."""
    graphs = [knn_graph(xy, config["neighbors"]) for xy in coordinates]
    m = config["transport_mass"]
    result: dict[str, Any] = {}
    for axis, axis_name in enumerate(config["axes"]):
        geometry = [
            window_matrices(xy, graph, axis, side, config)
            for side, (xy, graph) in enumerate(zip(coordinates, graphs, strict=True))
        ]
        (isource, left, sg), (itarget, right, tg) = geometry
        starts = common_starts(len(isource), m, config, axis)
        bests, branch_records = {}, {}
        archived = {"source_ids": isource, "target_ids": itarget, "starts": np.stack(starts)}
        for branch in BRANCHES:
            plans, metrics = solve_branch(left[branch], right[branch], starts, config)
            winner = min(range(len(plans)), key=lambda index: metrics[index]["loss"])
            bests[branch] = plans[winner]
            comparable = [plan_change(a, b, m) for a, b in itertools.combinations(plans, 2)]
            within = {key: max(item[key] for item in comparable) for key in comparable[0]}
            near_best = [
                i
                for i, value in enumerate(metrics)
                if value["loss"] <= metrics[winner]["loss"] + config["plan_objective_tie_tolerance"]
            ]
            branch_records[branch] = {
                "selected_start": winner,
                "near_best_starts": near_best,
                "within_branch_max_tv": within,
                "starts": metrics,
            }
            archived[f"{branch}_plans"] = np.stack(plans)
            archived[f"{branch}_source_distance"] = left[branch]
            archived[f"{branch}_target_distance"] = right[branch]
        np.savez_compressed(output / f"{axis_name}_predictions.npz", **archived)
        result[axis_name] = {
            "source_geometry": sg,
            "target_geometry": tg,
            "branches": branch_records,
            "ambient_restricted_change": plan_change(bests["ambient"], bests["restricted"], m),
            "loss_rows_objective_columns_plan": {
                branch: {
                    plan_name: loss_gradient(left[branch], right[branch], plan, m)[0]
                    for plan_name, plan in bests.items()
                }
                for branch in BRANCHES
            },
        }
        print(f"Finished {axis_name} window, 9 feasible plans saved.", flush=True)
    return result


def project(
    plan: Array, donor: NDArray[np.str_], config: dict[str, Any]
) -> dict[str, NDArray[Any]]:
    """Project literal annotations through a plan with donor rows and recipient columns."""
    names = np.unique(donor)
    votes = plan.T @ (donor[:, None] == names[None, :])
    mass = plan.sum(axis=0)
    winner = votes.argmax(axis=1)
    top = votes[np.arange(len(mass)), winner]
    confidence = np.divide(top, mass, out=np.zeros_like(top), where=mass > 0)
    coverage = mass * plan.shape[1]
    accepted = (coverage >= config["recipient_capacity_threshold"]) & (
        confidence >= config["label_vote_threshold"]
    )
    return {
        "predicted_labels": names[winner],
        "probability": confidence,
        "coverage": coverage,
        "accepted": accepted,
        "top_label_tied": (votes == top[:, None]).sum(axis=1) > 1,
    }


def annotation_metrics(
    truth: NDArray[np.str_], pred: NDArray[np.str_], mask: NDArray[np.bool_]
) -> dict[str, Any]:
    """Compute conditional AMI and literal agreement with defined coverage."""
    n = int(mask.sum())
    active = n >= 2 and len(np.unique(truth[mask])) > 1 and len(np.unique(pred[mask])) > 1
    return {
        "count": n,
        "denominator": len(mask),
        "coverage": n / len(mask),
        "ami": float(adjusted_mutual_info_score(truth[mask], pred[mask])) if active else None,
        "label_agreement": float(np.mean(truth[mask] == pred[mask])) if n else None,
    }


def score(
    coordinates: list[Array],
    sources: list[dict[str, Any]],
    result: dict[str, Any],
    frozen: dict[str, str],
    config: dict[str, Any],
    output: Path,
    h5: Any,
    resource_root: Path | None = None,
) -> dict[str, Any]:
    """Open annotation only after binding the complete prediction files by hash."""
    for name, digest in frozen.items():
        if sha256(output / name) != digest:
            raise ValueError(f"Frozen prediction artifact changed: {name}")
    labels = []
    for source, xy in zip(sources, coordinates, strict=True):
        with h5.h5py.File(
            checked_path(ROOT if resource_root is None else resource_root, source["path"]), "r"
        ) as handle:
            values = h5.read_strings(handle[source["annotation_key"]])
        if len(values) != len(xy) or np.any(values == ""):
            raise ValueError("Published annotation is missing or misbound.")
        labels.append(values)
    annotation: dict[str, Any] = {}
    for axis, fitted in result.items():
        direction_records = {}
        with np.load(output / f"{axis}_predictions.npz", allow_pickle=False) as data:
            source_labels = labels[0][data["source_ids"]]
            target_labels = labels[1][data["target_ids"]]
            projection_arrays: dict[str, NDArray[Any]] = {
                "source_reference": source_labels,
                "target_reference": target_labels,
                "source_xy": coordinates[0][data["source_ids"]],
                "target_xy": coordinates[1][data["target_ids"]],
            }
            plans = {
                name: data[f"{name}_plans"][fitted["branches"][name]["selected_start"]]
                for name in BRANCHES
            }
            for direction in ("forward", "backward"):
                projected = {
                    name: project(
                        plan if direction == "forward" else plan.T,
                        source_labels if direction == "forward" else target_labels,
                        config,
                    )
                    for name, plan in plans.items()
                }
                truth = target_labels if direction == "forward" else source_labels
                common = np.logical_and.reduce([p["accepted"] for p in projected.values()])
                per_branch = {}
                for branch, item in projected.items():
                    per_branch[branch] = {
                        "covered": annotation_metrics(
                            truth, item["predicted_labels"], item["accepted"]
                        ),
                        "common": annotation_metrics(truth, item["predicted_labels"], common),
                        "capacity_pass": int(
                            np.sum(item["coverage"] >= config["recipient_capacity_threshold"])
                        ),
                        "ties_among_accepted": int(
                            np.sum(item["top_label_tied"] & item["accepted"])
                        ),
                    }
                    for key, array in item.items():
                        projection_arrays[f"{direction}_{branch}_{key}"] = array
                projection_arrays[f"{direction}_common_mask"] = common
                direction_records[direction] = per_branch
        np.savez_compressed(output / f"{axis}_annotation_projection.npz", **projection_arrays)
        annotation[axis] = direction_records
    return annotation


def main() -> None:
    """Use the exact frozen design and seal predictions before post hoc scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--verify-inputs-only", action="store_true")
    args = parser.parse_args()
    resources = args.resource_root.resolve()
    source_identity = verify_source_contract(ROOT, "mosta")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    sources = json.loads((ROOT / config["input_schema"]).read_text(encoding="utf-8"))["files"]
    admitted = provider_files(ROOT, resources, "mosta")
    for source in sources:
        matching = [row for row in admitted if row["path"] == source["path"]]
        if len(matching) != 1 or any(
            source[key] != matching[0][key] for key in ("bytes", "sha256")
        ):
            raise ValueError("MOSTA public schema disagrees with provider identity.")
    expected = ["E9.5_E1S1.MOSTA.h5ad", "E10.5_E1S1.MOSTA.h5ad"]
    if [item["file_name"] for item in sources] != expected:
        raise ValueError("Unexpected MOSTA pair or source-target order.")
    spec = importlib.util.spec_from_file_location("public_mosta_validator", H5_VALIDATOR)
    if spec is None or spec.loader is None:
        raise ImportError("Bundled MOSTA validator cannot be loaded.")
    h5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h5)
    coords = [load_coordinates(source, h5, resources) for source in sources]
    if args.verify_inputs_only:
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "coordinate_rows": [len(x) for x in coords],
                    "fitting_started": False,
                }
            )
        )
        return
    output = new_artifact_directory(args.output_root.resolve(), "research", "mosta_path_diagnostic")
    print(output, flush=True)
    write_json(output / "effective_config.json", config)
    write_public_protocol(output, config, "MOSTA path-domain diagnostic; fixed graph and mass.")
    write_json(output / "public_input_binding.json", sources)
    archived = [ROOT / relative for relative in source_identity]
    archived += [ROOT / "code/configs/public_input_source_identities.json"]
    with zipfile.ZipFile(
        output / "source_snapshot.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in archived:
            archive.write(path, path.relative_to(ROOT).as_posix())
    write_json(
        output / "source_binding.json",
        {path.relative_to(ROOT).as_posix(): sha256(path) for path in archived},
    )
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "numpy": np.__version__,
            "POT": ot.__version__,
            "h5py": h5.h5py.__version__,
            "scipy": importlib.import_module("scipy").__version__,
            "sklearn": importlib.import_module("sklearn").__version__,
        },
    )
    try:
        results = predict(coords, config, output)
        write_json(output / "fit_diagnostics.json", results)
        paths = ["fit_diagnostics.json"] + [axis + "_predictions.npz" for axis in config["axes"]]
        sealed = {name: sha256(output / name) for name in paths}
        write_json(output / "prediction_seal.json", sealed)
        write_json(
            output / "annotation_metrics.json",
            score(coords, sources, results, sealed, config, output, h5, resources),
        )
    except (ValueError, RuntimeError, OSError) as error:
        write_json(output / "status.json", {"status": "failed", "reason": str(error)})
        raise
    write_json(
        output / "status.json",
        {"status": "complete", "windows": len(results), "biological_pairs": 1},
    )
    seal_directory(output)


if __name__ == "__main__":
    main()
