"""Fit conventional image transforms, then evaluate saved public structural points."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
import traceback
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Any, TypeAlias, cast

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.optimize import minimize  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.density_registration import (  # noqa: E402
    DensityRaster,
    Model,
    moments,
    prepare_density,
    symmetric_cosine_loss,
    transformation,
)
from run_research import ResourceMonitor  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
CONFIG = ROOT / "code/configs/merfish_image_registration_v1.json"


def _json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frame_diagonal(x: Array, y: Array) -> float:
    """Native pixel-center-extended diagonal, in the axes' unverified stored units."""
    return float(np.hypot(x[-1] - x[0] + x[1] - x[0], y[-1] - y[0] + y[1] - y[0]))


def initial_parameters(ratio: float, config: dict[str, Any]) -> list[tuple[int, Array]]:
    """144 image-only starts, deterministic parity/angle/scale index ordering."""
    starts = []
    for parity in config["parities"]:
        for angle in np.linspace(-np.pi, np.pi, config["rotation_initializations"], endpoint=False):
            for relative in config["relative_initial_scales"]:
                starts.append((parity, np.array([angle, np.log(ratio * relative), 0.0, 0.0])))
    return starts


def coverage(a: Array, b: Array, source: DensityRaster, target: DensityRaster) -> dict[str, float]:
    """Fixed-grid coordinate/density retention, not tissue-overlap mass estimation."""
    result = {}
    for name, first, second, matrix, offset in (
        ("source", source, target, a, b),
        ("target", target, source, np.linalg.inv(a), -np.linalg.solve(a, b)),
    ):
        xx, yy = np.meshgrid(first.x, first.y)
        mapped = np.column_stack((xx.ravel(), yy.ravel())) @ matrix.T + offset
        inside = (
            (mapped[:, 0] >= second.x[0])
            & (mapped[:, 0] <= second.x[-1])
            & (mapped[:, 1] >= second.y[0])
            & (mapped[:, 1] <= second.y[-1])
        )
        result[f"{name}_grid_inside_fraction"] = float(inside.mean())
        weights = first.image.ravel()
        result[f"{name}_density_weighted_inside_fraction"] = float(
            weights[inside].sum() / weights.sum()
        )
    return result


def _load_frame(config: dict[str, Any], side: str) -> tuple[DensityRaster, dict[str, Any]]:
    path = ROOT / config[f"{side}_frame"]
    with np.load(path, allow_pickle=False) as data:
        x, y, image = (np.asarray(data[k], dtype=float) for k in ("x", "y", "I"))
    if image.ndim != 3 or image.shape[0] != 1:
        raise ValueError("Expected the frozen single-channel density frame.")
    raw = image[0]
    metadata = {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256(path),
        "native_shape": list(raw.shape),
        "native_x_extent": [float(x[0]), float(x[-1])],
        "native_y_extent": [float(y[0]), float(y[-1])],
        "native_spacing": [float(x[1] - x[0]), float(y[1] - y[0])],
        "native_frame_diagonal": frame_diagonal(x, y),
        "raw_minimum": float(raw.min()),
        "raw_maximum": float(raw.max()),
        "negative_pixels": int(np.sum(raw < 0)),
        "actual_physical_unit": "unknown",
    }
    return (
        prepare_density(x, y, raw, config["max_edge"], config["smoothing_sigma_native_pixels"]),
        metadata,
    )


def fit_models(
    source: DensityRaster, target: DensityRaster, diagonal: float, config: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Bounded image-only multistart optimization. Does not accept evaluation paths."""
    cx, covariance_x = moments(source)
    cy, covariance_y = moments(target)
    ratio = float(np.sqrt(np.trace(covariance_y) / np.trace(covariance_x)))
    starts = initial_parameters(ratio, config)
    start_rows: list[dict[str, Any]] = []
    for index, (parity, parameters) in enumerate(starts):
        a, b = transformation(parameters, parity, cx, cy, diagonal, "similarity")
        loss = symmetric_cosine_loss(a, b, source, target)
        start_rows.append(
            {
                "index": index,
                "parity": parity,
                "loss": loss,
                "theta": float(parameters[0]),
                "log_scale": float(parameters[1]),
            }
        )
    selected: list[int] = []
    for parity in config["parities"]:
        candidates = [r for r in start_rows if r["parity"] == parity]
        selected.extend(
            r["index"]
            for r in sorted(candidates, key=lambda r: (r["loss"], r["index"]))[
                : config["seeds_per_parity"]
            ]
        )
    predictions: dict[str, dict[str, Any]] = {
        "identity": {
            "A": np.eye(2).tolist(),
            "b": [0.0, 0.0],
            "image_loss": symmetric_cosine_loss(np.eye(2), np.zeros(2), source, target),
            "selected_kind": "fixed_identity",
            "selected_optimizer_success": None,
            "selected_bound_hit": False,
        }
    }
    predictions["identity"].update(coverage(np.eye(2), np.zeros(2), source, target))
    optimizer_rows = []
    for model in ("similarity", "affine"):
        best_index = min(range(len(starts)), key=lambda i: (start_rows[i]["loss"], i))
        parity, initial = starts[best_index]
        best = np.r_[initial, [0.0, 0.0]] if model == "affine" else initial.copy()
        best_loss = start_rows[best_index]["loss"]
        selected_kind, selected_success, bound_hit = "initialization", None, False
        best_parity = parity
        if model == "affine" and predictions["similarity"]["image_loss"] < best_loss:
            inherited = predictions["similarity"]
            best = np.r_[inherited["parameters"], [0.0, 0.0]]
            best_loss, best_parity = inherited["image_loss"], inherited["parity"]
            selected_kind = "embedded_similarity"
            selected_success, bound_hit = (
                inherited["selected_optimizer_success"],
                inherited["selected_bound_hit"],
            )
        for seed in selected:
            parity, start = starts[seed]
            p0 = np.r_[start, [0.0, 0.0]] if model == "affine" else start.copy()
            bounds = [
                tuple(config["rotation_bounds"]),
                tuple(np.log(ratio * np.asarray(config["relative_scale_bounds"]))),
                tuple(config["normalized_translation_bounds"]),
                tuple(config["normalized_translation_bounds"]),
            ]
            if model == "affine":
                bounds += [
                    tuple(np.log(config["affine_anisotropy_bounds"])),
                    tuple(config["affine_shear_bounds"]),
                ]

            def objective(parameters: Array) -> float:
                matrix, offset = transformation(
                    parameters, parity, cx, cy, diagonal, cast(Model, model)
                )
                return symmetric_cosine_loss(matrix, offset, source, target)

            began = time.perf_counter()
            result = minimize(
                objective,
                p0,
                method=config["optimizer"],
                bounds=bounds,
                options={key: config[key] for key in ("maxfev", "maxiter", "xtol", "ftol")},
            )
            value = objective(result.x)
            finite = bool(np.isfinite(value) and np.isfinite(result.x).all())
            boundary = bool(
                any(
                    abs(p - lo) <= 1e-6 or abs(p - hi) <= 1e-6
                    for p, (lo, hi) in zip(result.x, bounds)
                )
            )
            optimizer_rows.append(
                {
                    "model": model,
                    "seed_index": seed,
                    "parity": parity,
                    "initial_loss": start_rows[seed]["loss"],
                    "endpoint_loss": value,
                    "success": bool(result.success),
                    "status": int(result.status),
                    "message": str(result.message),
                    "nfev": int(result.nfev),
                    "nit": int(result.nit),
                    "finite": finite,
                    "bound_hit": boundary,
                    "parameters": json.dumps(result.x.tolist()),
                    "seconds": time.perf_counter() - began,
                }
            )
            if finite and value < best_loss:
                best, best_loss, best_parity = result.x.copy(), value, parity
                selected_kind, selected_success, bound_hit = (
                    f"optimizer_seed_{seed}",
                    bool(result.success),
                    boundary,
                )
        a, b = transformation(best, best_parity, cx, cy, diagonal, cast(Model, model))
        predictions[model] = {
            "A": a.tolist(),
            "b": b.tolist(),
            "parameters": best.tolist(),
            "parity": best_parity,
            "image_loss": float(best_loss),
            "selected_kind": selected_kind,
            "selected_optimizer_success": selected_success,
            "selected_bound_hit": bound_hit,
            "determinant": float(np.linalg.det(a)),
            "condition_number": float(np.linalg.cond(a)),
            "source_centroid": cx.tolist(),
            "target_centroid": cy.tolist(),
            "moment_scale_ratio": ratio,
            **coverage(a, b, source, target),
        }
        logging.info(
            "FROZEN model %s image_loss %.12g selection %s", model, best_loss, selected_kind
        )
    return predictions, start_rows, optimizer_rows


def score_annotations(
    predictions: dict[str, dict[str, Any]], x: Array, y: Array, diagonal: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate every provider-ordered annotation once; no transform fitting here."""
    if (
        x.shape != y.shape
        or x.ndim != 2
        or x.shape[1] != 2
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Require paired finite two-coordinate annotations.")
    rows, summary = [], []
    for model, prediction in predictions.items():
        a, b = np.asarray(prediction["A"]), np.asarray(prediction["b"])
        transformed = x @ a.T + b
        errors = np.linalg.norm(transformed - y, axis=1)
        for index, (before, after, truth, error) in enumerate(zip(x, transformed, y, errors)):
            rows.append(
                {
                    "model": model,
                    "annotation_index": index,
                    "source_x": float(before[0]),
                    "source_y": float(before[1]),
                    "mapped_x": float(after[0]),
                    "mapped_y": float(after[1]),
                    "target_x": float(truth[0]),
                    "target_y": float(truth[1]),
                    "error_stored_units": float(error),
                    "error_target_diagonal": float(error / diagonal),
                }
            )
        summary.append(
            {
                "model": model,
                "annotations": len(x),
                "image_loss": prediction["image_loss"],
                "mean_error_stored_units": float(errors.mean()),
                "median_error_stored_units": float(np.median(errors)),
                "max_error_stored_units": float(errors.max()),
                "mean_error_target_diagonal": float(errors.mean() / diagonal),
                "median_error_target_diagonal": float(np.median(errors) / diagonal),
                "max_error_target_diagonal": float(errors.max() / diagonal),
                "points_better_than_identity": 0,
            }
        )
    baseline = np.array([r["error_stored_units"] for r in rows if r["model"] == "identity"])
    for record in summary:
        errors = np.array([r["error_stored_units"] for r in rows if r["model"] == record["model"]])
        record["points_better_than_identity"] = int(np.sum(errors < baseline))
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research") or (run / "effective_config.json").exists():
        raise ValueError("Use a fresh allocated research directory; refuse overwrite.")
    logging.basicConfig(
        filename=run / "execution.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8",
    )
    started = time.perf_counter()
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        admission_path = (
            ROOT / "runs/quality/biological_reference_admission_001/reference_use_binding.json"
        )
        admission = json.loads(admission_path.read_text(encoding="utf-8"))
        _json(run / "effective_config.json", config)
        source_files = [
            Path(__file__),
            ROOT / "code/src/paper2_alignment/density_registration.py",
            CONFIG,
            run / "protocol.md",
            admission_path,
            ROOT / "code/scripts/inspect_public_landmark_reference.py",
            ROOT / "code/scripts/score_merfish_density_endpoints.py",
            ROOT / "code/scripts/project_runtime.py",
            ROOT / "code/scripts/run_research.py",
            ROOT / "code/scripts/Start-Research.ps1",
            ROOT / "code/tests/test_density_registration.py",
            ROOT / "code/tests/test_merfish_registration_runner.py",
        ]
        _json(
            run / "source_binding.json",
            {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_files},
        )
        with zipfile.ZipFile(run / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in source_files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        _json(
            run / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": version("numpy"),
                "scipy": version("scipy"),
            },
        )
        with ResourceMonitor() as monitor:
            source, source_meta = _load_frame(config, "source")
            target, target_meta = _load_frame(config, "target")
            _json(run / "input_bindings.json", {"source": source_meta, "target": target_meta})
            np.savez_compressed(
                run / "processed_frames.npz",
                source_x=source.x,
                source_y=source.y,
                source_image=source.image,
                target_x=target.x,
                target_y=target.y,
                target_image=target.image,
            )
            logging.info("PHASE1 images prepared and hashed; no annotation coordinates decoded")
            diagonal = target_meta["native_frame_diagonal"]
            predictions, starts, optimization = fit_models(source, target, diagonal, config)
            _csv(run / "initialization_results.csv", starts)
            _csv(run / "optimizer_results.csv", optimization)
            _json(run / "predictions.json", predictions)
            _json(
                run / "predictions_frozen.json",
                {
                    name: sha256(run / name)
                    for name in (
                        "processed_frames.npz",
                        "initialization_results.csv",
                        "optimizer_results.csv",
                        "predictions.json",
                    )
                },
            )
            logging.info(
                "PHASE2 all transforms and optimizer records frozen "
                "before decoding reference coordinates"
            )
            if admission["ordered_pairing_and_xy_convention_supported"]:
                # The inert reader returns primitive coordinates without executing pickle.
                from inspect_public_landmark_reference import _reference_details

                decoded = []
                for side in ("source", "target"):
                    metadata, points = _reference_details(ROOT / config[f"{side}_reference"])
                    decoded.append(np.array(points, dtype=float))
                    _json(run / f"{side}_reference_binding.json", metadata)
                if len(decoded[0]) != 13 or len(decoded[1]) != 13:
                    raise ValueError("Provider's declared thirteen-point pair changed.")
                rows, summary = score_annotations(predictions, decoded[0], decoded[1], diagonal)
                _csv(run / "per_annotation_errors.csv", rows)
                _csv(run / "registration_summary.csv", summary)
                from score_merfish_density_endpoints import score_endpoints

                score_endpoints(run)
                _json(
                    run / "evaluation_status.json",
                    {
                        "status": "PASS for conditional published-annotation scoring",
                        "independent_anatomical_reannotation": False,
                        "blind_benchmark": False,
                        "biological_pairs": 1,
                    },
                )
            else:
                _json(
                    run / "evaluation_status.json",
                    {
                        "status": "NOT_PERFORMED",
                        "reason": "Provider pairing/convention insufficient",
                    },
                )
            logging.info("PHASE3 reference evaluation finished; no model or parameter changes")
        resources = {
            "elapsed_seconds": time.perf_counter() - started,
            "sampled_peak_rss_mib": monitor.peak / 2**20,
        }
        _json(run / "resources.json", resources)
        _json(
            run / "status.json",
            {
                "execution": "PASS",
                "global_optimality": "NOT_CERTIFIED",
                "new_algorithm_approved": False,
                "formal_LAC_real_data_comparison": "NO-GO",
            },
        )
        _json(
            run / "sha256_manifest.json",
            {
                p.relative_to(run).as_posix(): sha256(p)
                for p in sorted(run.rglob("*"))
                if p.is_file()
            },
        )
        print(json.dumps({"run": run.name, **resources}))
    except Exception as error:
        logging.exception("Structural image diagnostic failed")
        _json(run / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        _json(run / "status.json", {"execution": "FAIL", "error": str(error)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
