"""Run and independently score all four previously declared ROI controls."""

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
    RADIUS_UM,
    SOURCE,
    WORK,
    interpolation,
    read,
    write,
)

from paper2_alignment.anatomical_path_exposure import inside_ring  # noqa: E402
from paper2_alignment.histology_landmark_readout import landmark_readout  # noqa: E402
from run_mosta_path_diagnostic import common_starts, plan_change, solve_branch  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
LOCATIONS = ("Rep1", "Rep2")
INPUT_METRICS = ("ambient_um", "nominal_um", "inset_um")
SEALED_FILES = ("roi_sealed_plans.npz", "roi_fit_diagnostics.json", "roi_prospective_protocol.md")


def panel(roi: int) -> tuple[list[Array], list[dict[str, Array]], dict[str, str]]:
    """Load the same fixed native endpoints in every arm, with a common scale."""
    locations: list[Array] = []
    distances: list[dict[str, Array]] = []
    hashes: dict[str, str] = {}
    published = read(WORK / "roi_prospective_bindings.json")["path_matrices_sha256"]
    for name in LOCATIONS:
        filename = f"{name.lower()}_roi_{roi}_paths.npz"
        path = WORK / filename
        digest = sha256(_frozen_input(path))
        if digest != published[filename]:
            raise ValueError("A frozen ROI metric array has changed.")
        with np.load(_frozen_input(path), allow_pickle=False) as data:
            xy = data["native_xys_um"]
            if xy.shape != (192, 2) or len(np.unique(data["native_cell_ids"])) != 192:
                raise ValueError("Invalid 192-point ROI geometry.")
            a, b, c = (data[key] for key in INPUT_METRICS)
            d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
        scale = float(np.median(a[np.triu_indices(len(xy), 1)]))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("The ambient ROI scale must be positive.")
        locations.append(xy)
        distances.append(
            {arm: array / scale for arm, array in zip(ARMS, (a, b, c, d), strict=True)}
        )
        hashes[filename] = digest
    return locations, distances, hashes


def fit() -> None:
    """Keep all domains, frozen endpoints and starts without reading any landmark file."""
    config = read(SOURCE)
    starts = common_starts(192, config["transport_mass"], config, 0)
    saved: dict[str, Array] = {}
    audit = {}
    for roi in range(4):
        locations, matrices, hashes = panel(roi)
        prefix = f"r{roi}"
        chosen = {}
        metrics = {}
        tv = {}
        for arm in ARMS:
            plans, logs = solve_branch(matrices[0][arm], matrices[1][arm], starts, config)
            chosen[arm] = min(range(len(logs)), key=lambda k: (logs[k]["loss"], k))
            saved[f"{prefix}_{arm}"] = np.stack(plans)
            metrics[arm] = logs
            tv[arm] = [
                plan_change(a, b, config["transport_mass"])
                for a, b in zip(saved[f"{prefix}_ambient"], plans, strict=True)
            ]
        saved[f"{prefix}_rep1_xy_um"], saved[f"{prefix}_rep2_xy_um"] = locations
        audit[str(roi)] = {
            "matrix_sha256": hashes,
            "chosen_start": chosen,
            "solver": metrics,
            "same_start_vs_ambient": tv,
        }
        print(roi, {arm: [entry["loss"] for entry in m] for arm, m in metrics.items()}, flush=True)
    np.savez_compressed(WORK / SEALED_FILES[0], **saved)
    write(
        WORK / SEALED_FILES[1],
        {"config": config, "reference_opened": False, "results": audit},
    )
    write(
        WORK / "roi_prediction_seal.json",
        {key: sha256(_frozen_input(WORK / key)) for key in SEALED_FILES},
    )


def score_roi(
    roi: int,
    xys: tuple[Array, Array],
    native_rings: tuple[Array, Array],
    labels: tuple[Array, Array],
    diagonals: tuple[float, float],
    plans: dict[str, Array],
    mass: float,
) -> dict[str, Any]:
    """Keep all three paired identities and flag any label outside the ROI on either side."""
    valid = inside_ring(labels[0], native_rings[0]) & inside_ring(labels[1], native_rings[1])
    idx = np.flatnonzero(valid)
    result: dict[str, Any] = {
        "roi": roi,
        "total_reference_pairs": len(valid),
        "in_both_nominal_roi": idx.tolist(),
        "excluded_outside_either_roi": np.flatnonzero(~valid).tolist(),
    }
    if not len(idx):
        result["status"] = "no_structural_pair_in_both_nominal_rois"
        return result
    x, y = xys
    lx, ly = (marks[idx] for marks in labels)
    strict = landmark_readout(
        x,
        y,
        np.full(len(x), 1 / len(x)),
        np.full(len(y), 1 / len(y)),
        plans,
        lx,
        ly,
        diagonals,
        (RADIUS_UM, RADIUS_UM),
        mass,
    )
    for direction, diagonal in zip(("forward", "reverse"), diagonals[::-1], strict=True):
        for arm in ARMS:
            metrics = strict[direction]["methods"][arm]
            error = metrics["common_mean_error"]
            metrics["all_arm_common_mean_error_um"] = (
                error * diagonal if error is not None else None
            )
    dx, dy = diagonals
    result.update(
        status="scored_where_covered",
        strict_nearest=strict,
        coarse={
            "forward": interpolation(x, y, dy, plans, lx, ly, native_rings[0]),
            "reverse": interpolation(
                y, x, dx, {arm: p.T for arm, p in plans.items()}, ly, lx, native_rings[1]
            ),
        },
    )
    return result


def score() -> None:
    """Use the external marks only when every ROI solver plan has been sealed."""
    seal = read(WORK / "roi_prediction_seal.json")
    if any(sha256(_frozen_input(WORK / key)) != expected for key, expected in seal.items()):
        raise ValueError("ROI predictions or protocol changed after sealing.")
    intake_manifest = read(INTAKE / "sha256_manifest.json")
    reference_name = "reference_quarantine/reference_xy_um.json"
    domain_name = "geometry_input/domain.json"
    for key in (reference_name, domain_name):
        if sha256(_frozen_input(INTAKE / key)) != intake_manifest[key]:
            raise ValueError("ROI input frame or scoring reference differs.")
    spec = read(INTAKE / reference_name)
    if spec["pair_keys"] != [0, 1, 2]:
        raise ValueError("The full set of three pre-existing pairs is required.")
    labels = (np.asarray(spec["points"]["Rep1"]), np.asarray(spec["points"]["Rep2"]))
    frames = read(INTAKE / "intake_verification.json")["sections"]
    diagonals = (
        float(
            np.linalg.norm(
                np.asarray(frames["Rep1"]["native_xy_max_um"]) - frames["Rep1"]["native_xy_min_um"]
            )
        ),
        float(
            np.linalg.norm(
                np.asarray(frames["Rep2"]["native_xy_max_um"]) - frames["Rep2"]["native_xy_min_um"]
            )
        ),
    )
    binding = read(INTAKE / domain_name)["rep2_to_rep1_domain_anchor_fit"]
    matrix = np.linalg.inv(np.asarray(binding["linear"]))
    shift = np.asarray(binding["shift"])
    summary = read(WORK / SEALED_FILES[1])
    results = []
    membership = []
    with np.load(_frozen_input(WORK / SEALED_FILES[0]), allow_pickle=False) as arrays:
        for roi, box in read_rois():
            choice = summary["results"][str(roi)]["chosen_start"]
            plans = {arm: arrays[f"r{roi}_{arm}"][choice[arm]] for arm in ARMS}
            xy = (arrays[f"r{roi}_rep1_xy_um"], arrays[f"r{roi}_rep2_xy_um"])
            rings = (0.2125 * box, 0.2125 * ((box - shift) @ matrix))
            first = inside_ring(labels[0], rings[0])
            second = inside_ring(labels[1], rings[1])
            membership.append(
                {
                    "roi": roi,
                    "rep1_ids": np.flatnonzero(first).tolist(),
                    "rep2_ids": np.flatnonzero(second).tolist(),
                    "paired_ids": np.flatnonzero(first & second).tolist(),
                }
            )
            results.append(
                score_roi(
                    roi, xy, rings, labels, diagonals, plans, summary["config"]["transport_mass"]
                )
            )
    write(
        WORK / "roi_structural_scores.json",
        {
            "independent_specimens": 1,
            "reference_sha256": intake_manifest[reference_name],
            "maximum_reference_pairs_per_roi": 3,
            "strict_radius_um": RADIUS_UM,
            "per_domain": results,
        },
    )
    write(
        WORK / "roi_reference_coverage.json",
        {
            "scope": "geometric membership only, after completing independent ROI audits",
            "results": membership,
        },
    )


def main() -> None:
    """Separate solver and landmark stages into different processes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        score()


if __name__ == "__main__":
    main()
