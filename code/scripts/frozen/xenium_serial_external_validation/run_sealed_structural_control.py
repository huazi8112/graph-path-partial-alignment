"""Fit the common-box null control, then score separately frozen structural marks."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

from project_runtime import prepare_runtime, sha256  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial import Delaunay  # type: ignore[import-untyped] # noqa: E402

from paper2_alignment.anatomical_path_exposure import inside_ring  # noqa: E402
from paper2_alignment.histology_landmark_readout import landmark_readout  # noqa: E402
from run_mosta_path_diagnostic import (  # noqa: E402
    common_starts,
    loss_gradient,
    plan_change,
    solve_branch,
)

Array: TypeAlias = NDArray[np.float64]
WORK = ROOT / "runs/research/xenium_serial_external_validation_001"
PRECEDING = ROOT / "runs/research/xenium_serial_path_exposure_001"
INTAKE = ROOT / "runs/quality/xenium_serial_input_intake_001"
SOURCE = ROOT / "code/configs/mosta_path_diagnostic_v1.json"
ARMS = ("ambient", "nominal", "inset", "euclidean")
RADIUS_UM = 30.0
MASS_CUTOFF = 1e-12


def read(path: Path) -> Any:
    """Read a UTF-8 JSON receipt."""
    return json.loads(_frozen_input(path).read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    """Write a new result exclusively."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def matrices() -> tuple[list[dict[str, Array]], list[Array]]:
    """Rebind the saved panels and retain the shared ambient scaling per slice."""
    expected = read(PRECEDING / "sha256_manifest.json")
    distances: list[dict[str, Array]] = []
    locations = []
    for sample in ("Rep1", "Rep2"):
        key = f"{sample}_distances.npz"
        path = PRECEDING / key
        if sha256(_frozen_input(path)) != expected[key]:
            raise ValueError("Frozen shared-box distance file changed.")
        with np.load(_frozen_input(path), allow_pickle=False) as data:
            xy = data["xy_um"]
            ambient = data["ambient_um"]
            if xy.shape != (192, 2):
                raise ValueError("Frozen panel shape is invalid.")
            scale = float(np.median(ambient[np.triu_indices(len(xy), 1)]))
            direct = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
            tables = (ambient, data["restricted_um"], data["inward_um"], direct)
        distances.append({arm: value / scale for arm, value in zip(ARMS, tables, strict=True)})
        locations.append(xy)
    return distances, locations


def fit() -> None:
    """Run all four arms from the same starts without the landmark directory."""
    config = read(SOURCE)
    distances, locations = matrices()
    starts = common_starts(192, config["transport_mass"], config, 0)
    stored: dict[str, Array] = {}
    selected: dict[str, int] = {}
    solver_metrics = {}
    for arm in ARMS:
        plans, metrics = solve_branch(distances[0][arm], distances[1][arm], starts, config)
        stored[arm] = np.stack(plans)
        selected[arm] = min(range(len(metrics)), key=lambda k: (metrics[k]["loss"], k))
        solver_metrics[arm] = metrics
        print(arm, selected[arm], [m["loss"] for m in metrics], flush=True)
    cross = {}
    drifts = {}
    within = {}
    mass = config["transport_mass"]
    for arm in ARMS:
        plan = stored[arm][selected[arm]]
        cross[arm] = {
            cost: loss_gradient(distances[0][cost], distances[1][cost], plan, mass)[0]
            for cost in ARMS
        }
        drifts[arm] = [
            plan_change(a, b, mass) for a, b in zip(stored["ambient"], stored[arm], strict=True)
        ]
        within[arm] = [
            plan_change(stored[arm][a], stored[arm][b], mass)
            for a, b in itertools.combinations(range(len(starts)), 2)
        ]
    np.savez_compressed(
        WORK / "sealed_plans.npz", **stored, source_xy=locations[0], target_xy=locations[1]
    )
    write(
        WORK / "fit_diagnostics.json",
        {
            "pinned_geometry_sha256": {
                sample: sha256(_frozen_input(PRECEDING / f"{sample}_distances.npz"))
                for sample in ("Rep1", "Rep2")
            },
            "base_config_sha256": sha256(_frozen_input(SOURCE)),
            "config": config,
            "scoring_reference_opened": False,
            "chosen_start": selected,
            "solver": solver_metrics,
            "selected_cross_objectives": cross,
            "same_start_vs_ambient": drifts,
            "within_arm_by_start_pair": within,
        },
    )
    write(
        WORK / "prediction_seal.json",
        {
            key: sha256(_frozen_input(WORK / key))
            for key in ("sealed_plans.npz", "fit_diagnostics.json", "prospective_protocol.md")
        },
    )


def interpolation(
    x: Array,
    y: Array,
    target_diagonal: float,
    plans: dict[str, Array],
    source_points: Array,
    target_points: Array,
    polygon: Array,
) -> dict[str, Any]:
    """Score the fixed mesh for the published points, retaining abstentions."""
    mesh = Delaunay(x)
    hits = mesh.find_simplex(source_points)
    inside = inside_ring(source_points, polygon) & (hits >= 0)
    result: dict[str, Any] = {arm: {"rows": []} for arm in plans}
    for i, (mark, reference) in enumerate(zip(source_points, target_points, strict=True)):
        triangle = int(hits[i])
        if not inside[i]:
            for arm in plans:
                result[arm]["rows"].append({"landmark_id": i, "status": "geometry_miss"})
            continue
        transform = mesh.transform[triangle]
        affine = transform[:2] @ (mark - transform[2])
        beta = np.append(affine, 1.0 - affine.sum())
        if beta.min() < -1e-10:
            raise ValueError("Unexpected negative mesh interpolation weights.")
        beta = np.maximum(beta, 0)
        beta /= beta.sum()
        vertices = mesh.simplices[triangle]
        max_distance = float(np.linalg.norm(x[vertices] - mark, axis=1).max())
        for arm, plan in plans.items():
            row = beta @ plan[vertices]
            mass = float(row.sum())
            item = {
                "landmark_id": i,
                "status": "covered" if mass > MASS_CUTOFF else "zero_row",
                "max_triangle_vertex_distance_um": max_distance,
                "interpolated_mass": mass,
                "point_error_um": None,
                "point_error_target_diagonal": None,
            }
            if mass > MASS_CUTOFF:
                predicted = row @ y / mass
                error = float(np.linalg.norm(predicted - reference))
                item.update(
                    point_error_um=error,
                    point_error_target_diagonal=error / target_diagonal,
                    prediction_um=predicted.tolist(),
                )
            result[arm]["rows"].append(item)
    common = [
        i
        for i in range(len(source_points))
        if all(result[arm]["rows"][i]["status"] == "covered" for arm in plans)
    ]
    for metrics in result.values():
        metrics["coverage"] = sum(row["status"] == "covered" for row in metrics["rows"])
        metrics["geometry_miss"] = sum(row["status"] == "geometry_miss" for row in metrics["rows"])
        metrics["zero_row"] = sum(row["status"] == "zero_row" for row in metrics["rows"])
        metrics["all_arm_common_mean_error_um"] = (
            sum(metrics["rows"][i]["point_error_um"] for i in common) / len(common)
            if common
            else None
        )
    return {"methods": result, "common_landmark_ids": common}


def score() -> None:
    """Release the score file only after checking the prediction seal."""
    seal = read(WORK / "prediction_seal.json")
    if any(sha256(_frozen_input(WORK / key)) != digest for key, digest in seal.items()):
        raise ValueError("Sealed prediction or scoring protocol differs.")
    reference_key = "reference_quarantine/reference_xy_um.json"
    mask_key = "geometry_input/domain.json"
    metadata = read(INTAKE / "sha256_manifest.json")
    for key in (reference_key, mask_key):
        if sha256(_frozen_input(INTAKE / key)) != metadata[key]:
            raise ValueError("Archived evaluation or domain identity differs.")
    lookup = read(INTAKE / reference_key)
    if lookup["pair_keys"] != [0, 1, 2]:
        raise ValueError("The external score must keep all three pairs.")
    lx, ly = (np.asarray(lookup["points"][side]) for side in ("Rep1", "Rep2"))
    native = read(INTAKE / "intake_verification.json")["sections"]
    dx, dy = (
        float(
            np.linalg.norm(
                np.asarray(native[s]["native_xy_max_um"]) - native[s]["native_xy_min_um"]
            )
        )
        for s in ("Rep1", "Rep2")
    )
    diagnostics = read(WORK / "fit_diagnostics.json")
    with np.load(_frozen_input(WORK / "sealed_plans.npz"), allow_pickle=False) as arrays:
        x, y = arrays["source_xy"], arrays["target_xy"]
        plans = {arm: arrays[arm][diagnostics["chosen_start"][arm]] for arm in ARMS}
    strict = landmark_readout(
        x,
        y,
        np.full(len(x), 1 / len(x)),
        np.full(len(y), 1 / len(y)),
        plans,
        lx,
        ly,
        (dx, dy),
        (RADIUS_UM, RADIUS_UM),
        diagnostics["config"]["transport_mass"],
    )
    for direction, length in (("forward", dy), ("reverse", dx)):
        for arm in ARMS:
            statistics = strict[direction]["methods"][arm]
            e = statistics["common_mean_error"]
            statistics["all_arm_common_mean_error_um"] = e * length if e is not None else None
    rings = read(INTAKE / mask_key)["rings"]
    coarse = {
        "forward": interpolation(x, y, dy, plans, lx, ly, np.asarray(rings["Rep1"])),
        "reverse": interpolation(
            y, x, dx, {arm: p.T for arm, p in plans.items()}, ly, lx, np.asarray(rings["Rep2"])
        ),
    }
    write(
        WORK / "independent_structural_scores.json",
        {
            "scope": "single previously specified native pair; public scoring-source separation",
            "reference_sha256": metadata[reference_key],
            "raters_blinded_in_this_project": False,
            "directions": 2,
            "independent_specimens": 1,
            "structures": 3,
            "strict_radius_um": RADIUS_UM,
            "native_observation_box_diagonal_um": [dx, dy],
            "strict_nearest_atom": strict,
            "coarse_interpolation": coarse,
        },
    )
    print("Sealed plans scored against all three external structural pairs.", flush=True)


def main() -> None:
    """Keep prediction and landmark evaluation in separate processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        score()


if __name__ == "__main__":
    main()
