"""Report every fixed-budget component-pair fit for the unscorable ROI 2."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402
from frozen_runtime import source_file as _frozen_source  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

from project_runtime import prepare_runtime, sha256  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from audit_published_rois import read_rois  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from run_sealed_structural_control import (  # noqa: E402
    ARMS,
    INTAKE,
    SOURCE,
    WORK,
    interpolation,
    read,
    write,
)
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped] # noqa: E402

from paper2_alignment.anatomical_path_exposure import inside_ring  # noqa: E402
from paper2_alignment.histology_landmark_readout import landmark_readout  # noqa: E402
from run_mosta_path_diagnostic import (  # noqa: E402
    common_starts,
    knn_graph,
    plan_change,
    solve_branch,
)

Array: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
PATH_SCOPE = WORK / "component_followup_protocol.md"
PRECEDING = ROOT / "runs/research/xenium_serial_path_exposure_001"


def native_rings() -> dict[str, Array]:
    """Return both ROI polygons in the same native units as the preflight."""
    domain = read(INTAKE / "geometry_input/domain.json")
    transform = domain["rep2_to_rep1_domain_anchor_fit"]
    inverse = np.linalg.inv(np.asarray(transform["linear"]))
    shift = np.asarray(transform["shift"])
    ring = dict(read_rois())[2]
    return {"Rep1": 0.2125 * ring, "Rep2": 0.2125 * ((ring - shift) @ inverse)}


def panels_for_side(
    name: str, ring: Array, config: dict[str, Any], metric_code: Any
) -> tuple[list[dict[str, Array]], dict[str, Any], dict[str, Array | IntArray]]:
    """Keep all qualifying inward components and sample by the unchanged hash rule."""
    filename = INTAKE / f"geometry_input/{name}_native.npz"
    intake_manifest = read(INTAKE / "sha256_manifest.json")
    if sha256(_frozen_input(filename)) != intake_manifest[f"geometry_input/{name}_native.npz"]:
        raise ValueError("The original native frame has changed.")
    with np.load(_frozen_input(filename), allow_pickle=False) as data:
        xy, ids = data["xy_um"], data["cell_ids"]
    nominal_idx = np.flatnonzero(inside_ring(xy, ring))
    inward_idx = nominal_idx[metric_code.distance_to_boundary(xy[nominal_idx], ring) >= 30.0]
    full = knn_graph(xy, config["neighbors"])
    nominal = full[nominal_idx][:, nominal_idx]
    inset = full[inward_idx][:, inward_idx]
    _, labels = connected_components(inset, directed=False)
    groups = [np.flatnonzero(labels == i) for i in np.unique(labels)]
    groups.sort(key=lambda rows: (-len(rows), int(ids[inward_idx[rows]].min())))
    panel_size = config["endpoints_per_side"]
    labeled = np.full(len(inward_idx), -1, dtype=np.int64)
    output: list[dict[str, Array]] = []
    metadata = []

    def rank(i: int) -> bytes:
        value = f"{config['seed']}|{name}|{ids[inward_idx[i]]}".encode("ascii")
        return hashlib.sha256(value).digest()

    for component_id, rows in enumerate(groups):
        labeled[rows] = component_id
        if len(rows) < panel_size:
            continue
        if component_id != len(output):
            raise ValueError("Qualified components must precede small ones.")
        local = np.asarray(sorted(sorted(rows.tolist(), key=rank)[:panel_size]), dtype=np.int64)
        selected = inward_idx[local]
        coords = xy[selected]
        ambient: Array = metric_code.metric(full, selected)
        restricted: Array = metric_code.metric(nominal, np.searchsorted(nominal_idx, selected))
        inward: Array = metric_code.metric(inset, local)
        direct = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
        pair_index = np.triu_indices(panel_size, 1)
        scale = float(np.median(ambient[pair_index]))
        change_a = (restricted - ambient)[pair_index]
        change_b = (inward - ambient)[pair_index]
        tol = config["path_change_tolerance"] * scale
        if np.any(change_a < -tol) or np.any(change_b < change_a - tol):
            raise ValueError("A component's distances fail nesting.")
        metadata.append(
            {
                "component": component_id,
                "n_cells": len(rows),
                "pair_count": len(change_a),
                "nominal_longer": int(np.count_nonzero(change_a > tol)),
                "inset_longer": int(np.count_nonzero(change_b > tol)),
                "nominal_max_lengthening_um": float(change_a.max()),
            }
        )
        output.append(
            {
                "xy": coords,
                "ids": ids[selected],
                **{
                    name: dist / scale
                    for name, dist in zip(ARMS, (ambient, restricted, inward, direct), strict=True)
                },
            }
        )
    if len(output) < 2 or (labeled < 0).any():
        raise ValueError(
            "Component decomposition did not reproduce the documented multiple panels."
        )
    return (
        output,
        {"sizes": [len(rows) for rows in groups], "qualifying_panels": metadata},
        {"inset_xy": xy[inward_idx], "component_id": labeled},
    )


def get_prior() -> Any:
    """Reuse the frozen distance and erosion utilities."""
    filename = PRECEDING / "source_snapshot.py"
    spec = importlib.util.spec_from_file_location("frozen_xenium_paths", _frozen_source(filename))
    if spec is None or spec.loader is None:
        raise ImportError("The prior geometry module is absent.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit() -> None:
    """Build all component pairs from geometry and save fits before annotation scoring."""
    config = read(SOURCE)
    starts = common_starts(192, config["transport_mass"], config, 0)
    metric = get_prior()
    pools = {}
    study_cases = {}
    data_to_save: dict[str, Array | IntArray] = {}
    for sample, ring in native_rings().items():
        neighbors, ledger, stored = panels_for_side(sample, ring, config, metric)
        study_cases[sample] = ledger
        pools[sample] = neighbors
        data_to_save.update({f"{sample}_{k}": v for k, v in stored.items()})
        for i, cohort in enumerate(neighbors):
            for name, value in cohort.items():
                data_to_save[f"{sample}_c{i}_{name}"] = value
        print(sample, [k["n_cells"] for k in ledger["qualifying_panels"]], flush=True)
    outcomes = {}
    for i, source in enumerate(pools["Rep1"]):
        for j, target in enumerate(pools["Rep2"]):
            key = f"c{i}_{j}"
            chosen = {}
            audits = {}
            tv = {}
            for arm in ARMS:
                plans, logs = solve_branch(source[arm], target[arm], starts, config)
                chosen[arm] = min(range(len(logs)), key=lambda k: (logs[k]["loss"], k))
                data_to_save[f"{key}_{arm}"] = np.stack(plans)
                audits[arm] = logs
                tv[arm] = [
                    plan_change(a, b, config["transport_mass"])
                    for a, b in zip(data_to_save[f"{key}_ambient"], plans, strict=True)
                ]
            outcomes[key] = {
                "source_component": i,
                "target_component": j,
                "choices": chosen,
                "solver": audits,
                "same_start_tv_vs_ambient": tv,
            }
            print(key, chosen, flush=True)
    names = ("component_plans.npz", "component_fit_diagnostics.json", PATH_SCOPE.name)
    np.savez_compressed(WORK / names[0], **data_to_save)
    write(
        WORK / names[1],
        {
            "reference_opened": False,
            "per_section": study_cases,
            "pairs": outcomes,
            "transport_mass": config["transport_mass"],
        },
    )
    write(
        WORK / "component_prediction_seal.json",
        {name: sha256(_frozen_input(WORK / name)) for name in names},
    )


def score() -> None:
    """Evaluate all destination alternatives for the ground-truth source component."""
    seal = read(WORK / "component_prediction_seal.json")
    if any(sha256(_frozen_input(WORK / file)) != digest for file, digest in seal.items()):
        raise ValueError("Component predictions were changed after fit.")
    key = "reference_quarantine/reference_xy_um.json"
    if sha256(_frozen_input(INTAKE / key)) != read(INTAKE / "sha256_manifest.json")[key]:
        raise ValueError("The external landmark file changed.")
    reference = read(INTAKE / key)
    # Prior ROI membership was frozen before this post-hoc component diagnostic.
    eligible = read(WORK / "roi_reference_coverage.json")["results"][2]["paired_ids"]
    if eligible != [1] or reference["pair_keys"] != [0, 1, 2]:
        raise ValueError("Unexpected original ROI 2 membership.")
    clicks = {s: np.asarray(reference["points"][s])[eligible] for s in ("Rep1", "Rep2")}
    frames = read(INTAKE / "intake_verification.json")["sections"]
    diagonals = tuple(
        float(
            np.linalg.norm(
                np.asarray(frames[s]["native_xy_max_um"]) - frames[s]["native_xy_min_um"]
            )
        )
        for s in ("Rep1", "Rep2")
    )
    dx, dy = diagonals
    rings = native_rings()
    details = read(WORK / "component_fit_diagnostics.json")
    rows = {}
    with np.load(_frozen_input(WORK / "component_plans.npz"), allow_pickle=False) as saved:
        owners = {}
        for sample in ("Rep1", "Rep2"):
            distances = np.linalg.norm(saved[f"{sample}_inset_xy"] - clicks[sample][0], axis=1)
            owners[sample] = int(saved[f"{sample}_component_id"][int(np.argmin(distances))])
        for case, values in details["pairs"].items():
            i, j = values["source_component"], values["target_component"]
            x, y = saved[f"Rep1_c{i}_xy"], saved[f"Rep2_c{j}_xy"]
            plans = {arm: saved[f"{case}_{arm}"][values["choices"][arm]] for arm in ARMS}
            strict = landmark_readout(
                x,
                y,
                np.full(len(x), 1 / len(x)),
                np.full(len(y), 1 / len(y)),
                plans,
                clicks["Rep1"],
                clicks["Rep2"],
                (dx, dy),
                (30.0, 30.0),
                details["transport_mass"],
            )
            metric_input = (
                ("forward", "Rep1", "Rep2", i, j, x, y, dy, plans),
                ("reverse", "Rep2", "Rep1", j, i, y, x, dx, {arm: a.T for arm, a in plans.items()}),
            )
            results: dict[str, dict[str, Any]] = {}
            for direction, orig, dest, src, dst, p, q, diagonal, candidates in metric_input:
                if owners[orig] != src:
                    results[direction] = {"status": "different_from_landmark_source_component"}
                    continue
                results[direction] = {
                    "status": "scored_where_covered",
                    "target_component_contains_reference": owners[dest] == dst,
                    "strict": strict[direction],
                    "coarse": interpolation(
                        p, q, diagonal, candidates, clicks[orig], clicks[dest], rings[orig]
                    ),
                }
            rows[case] = results
    write(
        WORK / "component_structural_scores.json",
        {
            "phase": "post-hoc coverage explanation; fit blind to reference coordinates",
            "reference_pairs_total": 3,
            "paired_landmark_ids_in_roi": eligible,
            "owner_component_by_section": owners,
            "by_component_pair": rows,
        },
    )


def main() -> None:
    """Separate component fitting from structural scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    opts = parser.parse_args()
    if opts.stage == "fit":
        fit()
    else:
        score()


if __name__ == "__main__":
    main()
