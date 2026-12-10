"""Observable-only baseline execution and file snapshots; no private identity imports."""

from __future__ import annotations

import importlib
import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from .p07_contracts import PredictionPair, backend_mass
from .p07_prediction import (
    ObservedGraph,
    build_graph,
    feasible_initial,
    graph_distances,
    gw_score,
    kl_expression,
    plan_residuals,
    require_feasible,
    solve_expression,
    solve_geometry,
    validate_distances,
)
from .p11_baselines import load_paste2


def json_value(value: Any) -> Any:
    """Serialize native logs; nonfinite scalars remain explicit strings, never hidden zeros."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"unserialized_native_type": type(value).__name__, "representation": str(value)}


def save_json(path: Path, value: Any) -> None:
    """Exclusive JSON creation, including native warnings and unresolved stop states."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(json_value(value), stream, indent=2, ensure_ascii=False, allow_nan=False)


def save_array(path: Path, values: np.ndarray) -> None:
    """Store float64 plans/costs or integer graph indices losslessly, never replace files."""
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)


def geometry_files(pair: PredictionPair, mode: str, output: Path) -> dict[str, Any]:
    """Save observable graph edge lists and finite distances for one fixed graph mode."""
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for side, view in (("source", pair.source), ("target", pair.target)):
        graph = build_graph(view, mode)
        with (output / (side + "_edges.npz")).open("xb") as stream:
            np.savez_compressed(
                stream,
                first=graph.first,
                second=graph.second,
                weights=graph.weights,
                nodes=graph.node_count,
            )
        distances = graph_distances(graph)
        save_array(output / (side + "_distance.npy"), distances)
        records[side] = {
            "nodes": graph.node_count,
            "edges": len(graph.weights),
            "zero_weight_edges": int(np.sum(graph.weights == 0)),
            "connected": True,
        }
    return {"status": "PASS", "mode": mode, "graphs": records}


def load_graph(path: Path) -> ObservedGraph:
    """Read a saved edge list; no support labels or kNN reconstruction."""
    with np.load(path, allow_pickle=False) as data:
        return ObservedGraph(
            int(data["nodes"]), data["first"].copy(), data["second"].copy(), data["weights"].copy()
        )


def official_alignment(pair: PredictionPair, arm: str, output: Path, root: Path) -> dict[str, Any]:
    """Call hash-bound PASTE2 B1/B2 and capture actual low-level arrays/parameters/logs."""
    from anndata import AnnData  # type: ignore[import-untyped]

    official, provenance = load_paste2(root)
    save_json(output / "upstream_source.json", provenance)
    original = official.partial_fused_gromov_wasserstein
    calls: list[dict[str, Any]] = []

    def observed(*args: Any, **kwargs: Any) -> Any:
        bound = inspect.signature(original).bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        for key in ("M", "C1", "C2", "p", "q", "G0"):
            save_array(output / (key + ".npy"), np.asarray(values[key]))
        params = {
            key: values[key] for key in ("m", "alpha", "numItermax", "stopThr", "stopThr2", "tol")
        }
        save_json(output / "effective_parameters.json", params)
        result = original(*args, **kwargs)
        save_array(output / "native_returned_plan.npy", np.asarray(result[0]))
        save_json(output / "native_log.json", result[1])
        calls.append(params)
        return result

    left, right = AnnData(pair.source.features.copy()), AnnData(pair.target.features.copy())
    left.var_names = right.var_names = list(pair.gene_ids)
    left.obs_names = [f"source_{i}" for i in pair.source.node_index]
    right.obs_names = [f"target_{i}" for i in pair.target.node_index]
    left.obsm["spatial"] = pair.source.coordinates.copy()
    right.obsm["spatial"] = pair.target.coordinates.copy()
    initial = feasible_initial(pair.source.capacities, pair.target.capacities, pair.mass)
    effective_mass = backend_mass(pair.source.capacities, pair.target.capacities, pair.mass)
    setattr(official, "partial_fused_gromov_wasserstein", observed)
    caught: list[Any] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kwargs = {
                "alpha": 0.1,
                "G_init": initial,
                "a_distribution": pair.source.capacities,
                "b_distribution": pair.target.capacities,
                "return_obj": True,
                "verbose": False,
            }
            if arm == "B1":
                plan, native = official.partial_pairwise_align(
                    left, right, effective_mass, dissimilarity="kl", norm=True, **kwargs
                )
            else:
                cost = kl_expression(pair.source.features, pair.target.features)
                plan, native = official.partial_pairwise_align_given_cost_matrix(
                    left, right, cost, effective_mass, norm=False, **kwargs
                )
    finally:
        setattr(official, "partial_fused_gromov_wasserstein", original)
        save_json(output / "warnings.json", [str(item.message) for item in caught])
    if len(calls) != 1:
        raise ValueError("Expected exactly one official alignment call.")
    plan = np.asarray(plan, dtype=np.float64)
    require_feasible(plan, pair.source.capacities, pair.target.capacities, pair.mass)
    cost, cx, cy = [
        np.load(output / (key + ".npy"), allow_pickle=False) for key in ("M", "C1", "C2")
    ]
    expected_score = 0.9 * float(np.sum(cost * plan)) + 0.1 * pair.mass**2 * gw_score(
        cx, cy, plan, pair.mass
    )
    if abs(expected_score - native) > 1e-8 * max(1.0, abs(expected_score), abs(native)):
        raise ValueError("Official native objective and matrix re-score disagree.")
    log = json.loads((output / "native_log.json").read_text())
    return {
        "plan": plan,
        "status": "RETURNED_FEASIBLE_STOP_UNRESOLVED",
        "warnings": [str(item.message) for item in caught],
        "native_log": log,
        "objective": float(native),
        "matrix_objective": expected_score,
        "effective_parameters": {**calls[0], "m_nominal": pair.mass},
        "global_optimum_certified": False,
    }


def execute_arm(
    pair: PredictionPair, arm: str, output: Path, root: Path, geometry: Path | None = None
) -> dict[str, Any]:
    """One immutable arm, one fixed start; accepts no raw identities/shared masks."""
    pair.validate()
    output.mkdir(parents=True, exist_ok=False)
    if arm not in {f"B{i}" for i in range(7)} | {"O-full", "O-induced"}:
        raise ValueError("Unknown frozen arm.")
    save_json(
        output / "input_contract.json",
        {
            "arm": arm,
            "nodes": [len(pair.source.node_index), len(pair.target.node_index)],
            "mass": pair.mass,
            "private_identity_received": False,
        },
    )
    if arm in {"B1", "B2"}:
        record = official_alignment(pair, arm, output, root)
    else:
        a, b = pair.source.capacities, pair.target.capacities
        for key, value in (("p", a), ("q", b)):
            save_array(output / (key + ".npy"), value)
        ot = importlib.import_module("ot")
        owner = ot.partial if arm == "B0" else ot.gromov
        function_name = "partial_wasserstein" if arm == "B0" else "partial_gromov_wasserstein"
        original_solver = getattr(owner, function_name)

        def observed_solver(*args: Any, **kwargs: Any) -> Any:
            returned = original_solver(*args, **kwargs)
            save_array(output / "native_returned_plan.npy", np.asarray(returned[0]))
            save_json(output / "raw_solver_log.json", returned[1])
            return returned

        setattr(owner, function_name, observed_solver)
        try:
            record = _execute_pot_arm(pair, arm, output, geometry)
        finally:
            setattr(owner, function_name, original_solver)
        save_json(output / "native_log.json", record["native_log"])
        save_json(output / "effective_parameters.json", record["effective_parameters"])
        save_json(output / "warnings.json", record["warnings"])
    save_array(output / "plan.npy", record.pop("plan"))
    record.pop("initial", None)
    record["residuals"] = plan_residuals(
        np.load(output / "plan.npy", allow_pickle=False),
        pair.source.capacities,
        pair.target.capacities,
        pair.mass,
    )
    record["arm"] = arm
    save_json(output / "result.json", record)
    return record


def _execute_pot_arm(
    pair: PredictionPair, arm: str, output: Path, geometry: Path | None
) -> dict[str, Any]:
    """Frozen POT adapters; the outer wrapper records native output before feasibility checks."""
    if arm == "B0":
        cost = kl_expression(pair.source.features, pair.target.features)
        save_array(output / "M.npy", cost)
        return solve_expression(pair)
    else:
        if arm == "B3":
            dx, dy = cdist(pair.source.coordinates, pair.source.coordinates), cdist(
                pair.target.coordinates, pair.target.coordinates
            )
        else:
            if geometry is None:
                raise ValueError("This arm requires explicitly saved geometry.")
            dx = np.load(geometry / "source_distance.npy", allow_pickle=False)
            dy = np.load(geometry / "target_distance.npy", allow_pickle=False)
        validate_distances(dx)
        validate_distances(dy)
        cx, cy = dx**2, dy**2
        save_array(output / "C1.npy", cx)
        save_array(output / "C2.npy", cy)
        save_array(
            output / "G0.npy",
            feasible_initial(pair.source.capacities, pair.target.capacities, pair.mass),
        )
        return solve_geometry(cx, cy, pair)
