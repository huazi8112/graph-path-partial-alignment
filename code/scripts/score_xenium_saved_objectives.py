"""Score fixed Xenium couplings against the saved ambient and restricted metrics."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, TypeAlias

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
from project_runtime import prepare_runtime, sha256  # noqa: E402

prepare_runtime(ROOT)
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
MetricPair: TypeAlias = tuple[Array, Array]
Record: TypeAlias = dict[str, Any]
FIT = ROOT / "runs/research/xenium_serial_external_validation_001"
EXPOSURE = ROOT / "runs/research/xenium_serial_path_exposure_001"
ARMS = ("ambient", "nominal", "inset")
SAMPLES = ("Rep1", "Rep2")
N = 192
MASS = 0.75
EPS = 1e-10
TRI = np.triu_indices(N, 1)


def read(path: Path) -> Record:
    """Read a frozen JSON object."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return dict(value)


def verify(folder: Path, names: tuple[str, ...], bindings: Record) -> dict[str, str]:
    """Match selected inputs to their original SHA-256 bindings."""
    hashes = {}
    for name in names:
        digest = sha256(folder / name)
        if digest != bindings[name]:
            raise ValueError(f"Frozen input hash does not match: {name}")
        hashes[(folder / name).relative_to(ROOT).as_posix()] = digest
    return hashes


def unit_plan(plan: Array, tolerance: float) -> Array:
    """Verify the 192 × 192 source-by-target coupling and normalize by fixed mass."""
    if (
        plan.shape != (N, N)
        or not np.isfinite(plan).all()
        or plan.min() < 0
        or abs(float(plan.sum()) - MASS) > tolerance
        or any(float(plan.sum(axis=axis).max()) > 1 / N + tolerance for axis in (0, 1))
    ):
        raise ValueError("A frozen plan fails the prescribed mass or capacity constraints.")
    return plan / MASS


def metrics(
    path: Path, keys: tuple[str, str, str, str], coordinates: Array, tolerance: float
) -> tuple[tuple[Array, ...], tuple[Array, ...], tuple[int, ...], float]:
    """Bind endpoint order and return normalized metrics, finite-change masks and counts."""
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(coordinates, archive[keys[0]]):
            raise ValueError(f"Endpoint coordinates differ from fit archive: {path.name}")
        base, nominal, inset = (archive[key] for key in keys[1:])
    for matrix in (base, nominal, inset):
        if (
            matrix.shape != (N, N)
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0)
            or not np.array_equal(matrix, matrix.T)
            or np.any(matrix.diagonal() != 0)
        ):
            raise ValueError(f"Invalid frozen distance matrix: {path.name}")
    scale = float(np.median(base[TRI]))
    if scale <= 0:
        raise ValueError(f"Invalid ambient normalization: {path.name}")
    masks = []
    for restricted in (nominal, inset):
        delta = restricted - base
        if np.any(delta < -tolerance * scale):
            raise ValueError(f"Nested path distances decrease: {path.name}")
        masks.append((delta > tolerance * scale).astype(float))
    return (
        (base / scale, nominal / scale, inset / scale),
        tuple(masks),
        tuple(int(mask[TRI].sum()) for mask in masks),
        scale,
    )


def score(plan: Array, distances: MetricPair) -> float:
    """Evaluate the squared distortion of two independent draws from the unit coupling."""
    dx, dy = distances
    a, b = plan.sum(axis=1), plan.sum(axis=0)
    return float(a @ (dx**2) @ a + b @ (dy**2) @ b - 2 * np.sum(dx * (plan @ dy @ plan.T)))


def exposure(plan: Array, masks: MetricPair) -> tuple[float, float, float, float]:
    """Return source, target, intersection, and union probabilities of affected pairs."""
    mx, my = masks
    a, b = plan.sum(axis=1), plan.sum(axis=0)
    source = float(a @ mx @ a)
    target = float(b @ my @ b)
    both = float(np.sum(mx * (plan @ my @ plan.T)))
    union = source + target - both
    if both < -EPS or both > min(source, target) + EPS or union > 1 + EPS:
        raise ValueError("Weighted exposure is outside probability bounds.")
    return source, target, both, union


def direct(
    plan: Array, distances: MetricPair, masks: MetricPair
) -> tuple[float, float, float, float, float]:
    """Verify without contractions by enumerating nonzero coupling-edge pairs in chunks."""
    i, j = np.nonzero(plan)
    probabilities = plan[i, j]
    dx, dy = distances
    mx, my = masks
    totals = np.zeros(5)
    for start in range(0, len(i), 32):
        block = slice(start, start + 32)
        rows, cols = np.ix_(i[block], i), np.ix_(j[block], j)
        weight = probabilities[block, None] * probabilities[None, :]
        left, right = mx[rows].astype(bool), my[cols].astype(bool)
        values = ((dx[rows] - dy[cols]) ** 2, left, right, left & right, left | right)
        totals += [float(np.sum(weight * value)) for value in values]
    return float(totals[0]), float(totals[1]), float(totals[2]), float(totals[3]), float(totals[4])


def fit_panel(
    roi: int | None,
    diagnostics: Record,
    full_counts: Record,
    roi_counts: dict[tuple[str, int], Record],
    tolerance: float,
) -> tuple[list[Record], list[float], list[float]]:
    """Evaluate the same 192 × 192 plan arrays and three starts for the specified panel."""
    panel = "common" if roi is None else f"roi_{roi}"
    prefix = "" if roi is None else f"r{roi}_"
    filename = "sealed_plans.npz" if roi is None else "roi_sealed_plans.npz"
    coordinate_keys = ("source_xy", "target_xy") if roi is None else ("rep1_xy_um", "rep2_xy_um")
    distances, masks, counts, scales = [], [], [], []
    with np.load(FIT / filename, allow_pickle=False) as archive:
        for sample, coord_key in zip(SAMPLES, coordinate_keys, strict=True):
            if roi is None:
                path = EXPOSURE / f"{sample}_distances.npz"
                keys = ("xy_um", "ambient_um", "restricted_um", "inward_um")
                recorded = full_counts["sections"][sample]["panel"]
            else:
                path = FIT / f"{sample.lower()}_roi_{roi}_paths.npz"
                keys = ("native_xys_um", "ambient_um", "nominal_um", "inset_um")
                recorded = roi_counts[(sample, roi)]
            ds, ms, cs, scale = metrics(path, keys, archive[prefix + coord_key], tolerance)
            if cs != (recorded["nominal_longer"], recorded["inward_longer"]):
                raise ValueError(f"Archived exposure counts disagree on {panel} / {sample}.")
            if recorded["pairs"] != len(TRI[0]):
                raise ValueError(f"Archived exposure denominator differs on {panel} / {sample}.")
            distances.append(ds)
            masks.append(ms)
            counts.append(cs)
            scales.append(scale)
        plans = {arm: archive[prefix + arm] for arm in ARMS}
    if any(plans[arm].shape != (3, N, N) for arm in ARMS):
        raise ValueError(f"Unexpected start count on {panel}.")
    ds_ambient = (distances[0][0], distances[1][0])
    feasibility = float(diagnostics["config"]["feasibility_tolerance"])
    fit = diagnostics["solver"] if roi is None else diagnostics["results"][str(roi)]["solver"]
    rows: list[Record] = []
    residuals: list[float] = []
    independent_residuals: list[float] = []
    for start in range(3):
        original = plans["ambient"][start]
        p = unit_plan(original, feasibility)
        f_pp = score(p, ds_ambient)
        residuals.append(abs(f_pp - fit["ambient"][start]["loss"]))
        for index, arm in enumerate(ARMS[1:]):
            returned = plans[arm][start]
            s = unit_plan(returned, feasibility)
            ds_restricted = (distances[0][index + 1], distances[1][index + 1])
            active = (masks[0][index], masks[1][index])
            weighted_p = exposure(p, active)
            weighted_s = exposure(s, active)
            f_ps, f_sp, f_ss = (
                score(s, ds_ambient),
                score(p, ds_restricted),
                score(s, ds_restricted),
            )
            residuals.append(abs(f_ss - fit[arm][start]["loss"]))
            if start == 0:
                brute = direct(p, ds_restricted, active)
                independent_residuals.extend(
                    abs(observed - expected)
                    for observed, expected in zip(brute, (f_sp, *weighted_p), strict=True)
                )
            gap_ambient, gap_restricted = f_ps - f_pp, f_ss - f_sp
            row: Record = {
                "panel": panel,
                "start": start,
                "restricted_domain": arm,
                "unordered_pairs_per_side": len(TRI[0]),
                "source_affected_pairs": counts[0][index],
                "target_affected_pairs": counts[1][index],
                "source_scale_um": scales[0],
                "target_scale_um": scales[1],
                "equal_plan_arrays": bool(np.array_equal(original, returned)),
                "plan_tv": float(np.abs(p - s).sum() / 2),
                "ambient_loss_of_ambient_plan": f_pp,
                "ambient_loss_of_restricted_plan": f_ps,
                "restricted_loss_of_ambient_plan": f_sp,
                "restricted_loss_of_restricted_plan": f_ss,
                "change_for_fixed_ambient_plan": f_sp - f_pp,
                "change_for_fixed_restricted_plan": f_ss - f_ps,
                "gap_under_ambient": gap_ambient,
                "gap_under_restriction": gap_restricted,
                "strict_order_flip": bool(
                    (gap_ambient > EPS and gap_restricted < -EPS)
                    or (gap_ambient < -EPS and gap_restricted > EPS)
                ),
            }
            for label, weights in (("ambient", weighted_p), ("restricted", weighted_s)):
                row.update(
                    {
                        f"{label}_plan_exposure_{kind}": weight
                        for kind, weight in zip(("source", "target", "both", "union"), weights)
                    }
                )
            rows.append(row)
    return rows, residuals, independent_residuals


def main() -> None:
    """Verify sealed inputs and write CSV and JSON exclusively to an existing output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(ROOT / "runs/research") or not output.is_dir():
        raise ValueError("Initialize an unused project research output first.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if any((output / name).exists() for name in ("contrasts.csv", "verification.json")):
        raise ValueError("A report already exists in the target directory.")

    fit_hashes = read(FIT / "sha256_manifest.json")
    geometry_hashes = read(EXPOSURE / "sha256_manifest.json")
    roi_paths = tuple(f"{sample.lower()}_roi_{i}_paths.npz" for i in range(4) for sample in SAMPLES)
    sources = verify(
        FIT,
        (
            "prediction_seal.json",
            "roi_prediction_seal.json",
            "roi_prospective_bindings.json",
            "roi_exposure.json",
            "sealed_plans.npz",
            "fit_diagnostics.json",
            "roi_sealed_plans.npz",
            "roi_fit_diagnostics.json",
            *roi_paths,
        ),
        fit_hashes,
    )
    sources.update(
        verify(
            EXPOSURE,
            (
                "effective_config.json",
                "geometry_results.json",
                "Rep1_distances.npz",
                "Rep2_distances.npz",
            ),
            geometry_hashes,
        )
    )
    full = read(FIT / "fit_diagnostics.json")
    roi_fit = read(FIT / "roi_fit_diagnostics.json")
    for filename in ("prediction_seal.json", "roi_prediction_seal.json"):
        seal = read(FIT / filename)
        sources.update(verify(FIT, tuple(seal), seal))
    bindings = read(FIT / "roi_prospective_bindings.json")["path_matrices_sha256"]
    verify(FIT, roi_paths, bindings)
    for sample in SAMPLES:
        if full["pinned_geometry_sha256"][sample] != geometry_hashes[f"{sample}_distances.npz"]:
            raise ValueError(f"Frozen fit used a different geometry: {sample}.")
    if any(d["config"]["transport_mass"] != MASS for d in (full, roi_fit)):
        raise ValueError("Mass in frozen fit does not match protocol.")
    tolerance = float(read(EXPOSURE / "effective_config.json")["path_change_tolerance"])
    full_counts = read(EXPOSURE / "geometry_results.json")
    roi_counts = {
        (r["sample"], r["archive_roi_index"]): r["panel"]
        for r in read(FIT / "roi_exposure.json")["domains"]
    }
    rows, residuals, independent = [], [], []
    for roi in (None, 0, 1, 2, 3):
        records, archived, direct_residuals = fit_panel(
            roi, full if roi is None else roi_fit, full_counts, roi_counts, tolerance
        )
        rows.extend(records)
        residuals.extend(archived)
        independent.extend(direct_residuals)
    if max(residuals + independent) > EPS or len(rows) != 30:
        raise ValueError("Independent scoring or archived loss reproduction failed.")
    with (output / "contrasts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    verification = {
        "specimens": 1,
        "technical_contrasts": len(rows),
        "historical_objectives_reproduced": len(residuals),
        "max_historical_objective_residual": max(residuals),
        "independent_direct_summation_scalar_checks": len(independent),
        "max_direct_summation_residual": max(independent),
        "normalized_path_exposure_tolerance": tolerance,
        "absolute_verification_tolerance": EPS,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "frozen_sources_sha256": sources,
        "new_solves": 0,
        "landmark_files_opened": 0,
    }
    with (output / "verification.json").open("x", newline="\n", encoding="utf-8") as stream:
        json.dump(verification, stream, indent=2, allow_nan=False)
        stream.write("\n")
    from workflow_initialization import seal_directory

    seal_directory(output)
    logging.info(
        "Validated %s technical contrasts and %s archived objectives.", len(rows), len(residuals)
    )


if __name__ == "__main__":
    main()
