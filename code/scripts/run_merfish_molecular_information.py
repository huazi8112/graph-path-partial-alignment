"""One fixed-map molecular observation diagnostic; no registration or OT solving."""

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
from typing import Any, cast

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from scipy.sparse import load_npz  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.density_registration import Model, transformation  # noqa: E402
from paper2_alignment.molecular_field_diagnostic import (  # noqa: E402
    aggregate_fields,
    compare_fields,
)
from run_research import ResourceMonitor  # noqa: E402
from verify_merfish_density_frame import bridge_metrics  # noqa: E402

CONFIG = ROOT / "code/configs/merfish_molecular_information_v1.json"


def _json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixed_maps(old: Path) -> list[dict[str, Any]]:
    """Reconstruct the nine immutable density-derived records, without reference input."""
    prediction = json.loads((old / "predictions.json").read_text(encoding="utf-8"))
    frame = json.loads((old / "input_bindings.json").read_text(encoding="utf-8"))
    reference = prediction["similarity"]
    cx, cy = np.array(reference["source_centroid"]), np.array(reference["target_centroid"])
    diagonal = frame["target"]["native_frame_diagonal"]
    result = [
        {
            "map_id": "identity",
            "model": "identity",
            "seed_index": None,
            "parity": 1,
            "A": np.eye(2).tolist(),
            "b": [0.0, 0.0],
            "archived_density_loss": prediction["identity"]["image_loss"],
        }
    ]
    with (old / "optimizer_results.csv").open(encoding="utf-8", newline="") as stream:
        endpoints = list(csv.DictReader(stream))
    if len(endpoints) != 8:
        raise ValueError("Require precisely the eight frozen endpoint records.")
    for row in endpoints:
        parameters = np.array(json.loads(row["parameters"]), dtype=float)
        parity, seed = int(row["parity"]), int(row["seed_index"])
        matrix, offset = transformation(
            parameters, parity, cx, cy, diagonal, cast(Model, row["model"])
        )
        result.append(
            {
                "map_id": f"{row['model']}_seed_{seed:03d}",
                "model": row["model"],
                "seed_index": seed,
                "parity": parity,
                "A": matrix.tolist(),
                "b": offset.tolist(),
                "archived_density_loss": float(row["endpoint_loss"]),
            }
        )
    if len({r["map_id"] for r in result}) != 9:
        raise ValueError("Map identities must be unique; do not deduplicate geometric endpoints.")
    return result


def choose_maps(
    rows: list[dict[str, Any]], scorers: list[str], atol: float
) -> list[dict[str, Any]]:
    """Own-loss selection retains all frozen-tolerance optima; never accepts errors."""
    result = []
    for scorer in scorers:
        loss = min(float(row[scorer]) for row in rows)
        selected = [r["map_id"] for r in rows if float(r[scorer]) <= loss + atol]
        result.append(
            {
                "scorer": scorer,
                "minimum_loss": loss,
                "selected_map_ids": selected,
                "first_map_id": selected[0],
                "optimum_count": len(selected),
            }
        )
    return result


def archived_errors(old: Path, maps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load only already saved development errors, after every new score is frozen."""
    lookup = {}
    with (old / "per_annotation_errors.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "identity":
                lookup[("identity", int(row["annotation_index"]))] = float(
                    row["error_target_diagonal"]
                )
    with (old / "posthoc_endpoint_errors.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = f"{row['model']}_seed_{int(row['seed_index']):03d}"
            lookup[(key, int(row["annotation_index"]))] = float(row["error_target_diagonal"])
    if set(lookup) != {(r["map_id"], i) for r in maps for i in range(13)}:
        raise ValueError(
            "Archived reference errors must cover all nine named maps and thirteen points."
        )
    return [
        {
            "map_id": r["map_id"],
            "annotation_index": i,
            "development_error_target_diagonal": lookup[r["map_id"], i],
        }
        for r in maps
        for i in range(13)
    ]


def evaluate_selections(
    selected: list[dict[str, Any]], maps: list[dict[str, Any]], errors: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Describe every fixed map and selection tie, without annotation-based choice."""
    evaluations = []
    for item in maps:
        values = np.array(
            [
                r["development_error_target_diagonal"]
                for r in errors
                if r["map_id"] == item["map_id"]
            ]
        )
        if len(values) != 13:
            raise ValueError("All thirteen development reference locations must remain.")
        evaluations.append(
            {k: item[k] for k in ("map_id", "model", "seed_index", "parity")}
            | {
                "development_mean_error": float(values.mean()),
                "development_median_error": float(np.median(values)),
                "development_maximum_error": float(values.max()),
            }
        )
    lookup = {r["map_id"]: r for r in evaluations}
    rows = []
    for selection in selected:
        values = [lookup[key] for key in selection["selected_map_ids"]]
        first = lookup[selection["first_map_id"]]
        record = {
            **selection,
            "selected_map_ids": json.dumps(selection["selected_map_ids"]),
            "first_model": first["model"],
            "first_parity": first["parity"],
        }
        for metric in ("mean", "median", "maximum"):
            errors_for_ties = [r[f"development_{metric}_error"] for r in values]
            record.update(
                {
                    f"tie_best_{metric}_error": float(min(errors_for_ties)),
                    f"tie_worst_{metric}_error": float(max(errors_for_ties)),
                    f"tie_record_average_{metric}_error": float(np.mean(errors_for_ties)),
                }
            )
        rows.append(record)
    return evaluations, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research") or (run / "effective_config.json").exists():
        raise ValueError("Use a fresh allocated molecular-information run; refuse overwrite.")
    logging.basicConfig(
        filename=run / "execution.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )
    started = time.perf_counter()
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        _json(run / "effective_config.json", config)
        old, inputs = ROOT / config["map_run"], ROOT / config["input_run"]
        if (
            json.loads((inputs / "input_admission_status.json").read_text("utf-8"))[
                "counts_and_coordinate_views"
            ]
            != "PASS"
        ):
            raise ValueError(
                "The original coordinate/count views must pass public input admission."
            )
        roles = json.loads((inputs / "input_admission_config.json").read_text(encoding="utf-8"))
        admitted = json.loads((inputs / "input_admission_summary.json").read_text(encoding="utf-8"))
        expected_outputs = {
            name: value for item in admitted for name, value in item["outputs"].items()
        }
        for item in roles["table_roles"]:
            for suffix in ("rows", "gene_counts"):
                path = inputs / f"validated_inputs/{item['sample']}_{suffix}.npz"
                if sha256(path) != expected_outputs[path.relative_to(ROOT).as_posix()]:
                    raise ValueError(
                        "Original-coordinate/count input identity changed after admission."
                    )
        old_native = json.loads((old / "input_bindings.json").read_text(encoding="utf-8"))
        with np.load(inputs / "validated_inputs/feature_ids.npz", allow_pickle=False) as f:
            genes = f["genes"]
        if len(genes) != config["genes"] or genes.tolist() != roles["gene_columns"]:
            raise ValueError("Gene identity/order differs from all483 frozen admitted channels.")
        source_files = [
            Path(__file__),
            CONFIG,
            run / "protocol.md",
            ROOT / "code/src/paper2_alignment/molecular_field_diagnostic.py",
            ROOT / "code/scripts/verify_merfish_density_frame.py",
            ROOT / "code/src/paper2_alignment/density_registration.py",
            ROOT / "code/tests/test_molecular_field_diagnostic.py",
            ROOT / "code/tests/test_merfish_density_frame.py",
            ROOT / "code/tests/test_merfish_molecular_runner.py",
            ROOT / "code/scripts/Start-Research.ps1",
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
        maps = fixed_maps(old)
        _json(run / "fixed_maps.json", maps)
        bindings = {}
        bridges = {}
        rebuilt = {}
        fields = {}
        bridge = config["frame_bridge"]
        with ResourceMonitor() as monitor:
            # No reference-error file or landmark is accessed in phases1/2.
            for item in roles["table_roles"]:
                side, sample = item["side"], item["sample"]
                row_path = inputs / f"validated_inputs/{sample}_rows.npz"
                frame_path = ROOT / item["frame_path"]
                if sha256(frame_path) != old_native[side]["sha256"]:
                    raise ValueError(
                        "Native density-frame identity differs from the frozen map run."
                    )
                with np.load(row_path, allow_pickle=False) as rows:
                    coordinates = rows["coordinates"]
                with np.load(frame_path, allow_pickle=False) as native:
                    x, y, image = native["x"], native["y"], native["I"][0]
                metrics, density = bridge_metrics(
                    coordinates,
                    x,
                    y,
                    image,
                    dx=bridge["dx_stored_units"],
                    expand=bridge["expand"],
                    blur=bridge["blur_pixels_provider_convention"],
                    axis_atol=bridge["axis_max_error_atol"],
                    pixel_atol=bridge["pixel_max_error_atol"],
                    relative_atol=bridge["pixel_relative_l2_atol"],
                )
                bridges[side] = metrics
                rebuilt[side] = density
                bindings[f"{side}_row_metadata"] = {
                    "path": row_path.relative_to(ROOT).as_posix(),
                    "sha256": sha256(row_path),
                }
                bindings[f"{side}_native_frame"] = {
                    "path": frame_path.relative_to(ROOT).as_posix(),
                    "sha256": sha256(frame_path),
                }
            _json(run / "coordinate_bridge.json", bridges)
            np.savez_compressed(run / "coordinate_bridge_reconstruction.npz", **rebuilt)
            if any(r["status"] != "PASS" for r in bridges.values()):
                _json(
                    run / "status.json",
                    {
                        "execution": "STOPPED_PRECONDITION",
                        "coordinate_bridge": "FAIL",
                        "molecular_scoring": "NOT_RUN",
                        "new_algorithm_approved": False,
                    },
                )
                return 0
            logging.info("PHASE1 computational native-frame bridge passed; no transform fitted")
            with np.load(old / "processed_frames.npz", allow_pickle=False) as axes:
                for item in roles["table_roles"]:
                    side, sample = item["side"], item["sample"]
                    row_path = inputs / f"validated_inputs/{sample}_rows.npz"
                    count_path = inputs / f"validated_inputs/{sample}_gene_counts.npz"
                    with np.load(row_path, allow_pickle=False) as rows:
                        coordinates = rows["coordinates"]
                    counts = load_npz(count_path)
                    fields[side] = aggregate_fields(
                        coordinates,
                        counts,
                        axes[f"{side}_x"],
                        axes[f"{side}_y"],
                        sigma=config["sigma_reduced_pixels"],
                    )
                    bindings[f"{side}_gene_counts"] = {
                        "path": count_path.relative_to(ROOT).as_posix(),
                        "sha256": sha256(count_path),
                    }
                    del counts
            _json(
                run / "aggregation_diagnostics.json", {s: f.diagnostics for s, f in fields.items()}
            )
            np.savez_compressed(
                run / "observed_fields.npz",
                **{
                    f"{side}_{name}": getattr(field, name)
                    for side, field in fields.items()
                    for name in ("x", "y", "cell_density", "total_rna", "genes")
                },
                gene_ids=genes,
            )
            score_rows = []
            gene_rows: list[dict[str, Any]] = []
            vectors = []
            for item in maps:
                value = compare_fields(
                    fields["source"], fields["target"], np.array(item["A"]), np.array(item["b"])
                )
                vectors.append(value.gene_losses)
                score_rows.append(
                    {
                        k: item[k]
                        for k in (
                            "map_id",
                            "model",
                            "seed_index",
                            "parity",
                            "archived_density_loss",
                        )
                    }
                    | {
                        "cell_density": value.cell_density_loss,
                        "total_rna": value.total_rna_loss,
                        "mean_gene": float(value.gene_losses.mean()),
                    }
                )
                gene_rows.extend(
                    {
                        "map_id": item["map_id"],
                        "gene_index": g,
                        "gene_id": str(genes[g]),
                        "loss": float(loss),
                    }
                    for g, loss in enumerate(value.gene_losses)
                )
            np.savez_compressed(
                run / "gene_channel_losses.npz",
                map_ids=np.array([r["map_id"] for r in maps]),
                gene_ids=genes,
                losses=np.stack(vectors),
            )
            _csv(run / "candidate_scores.csv", score_rows)
            _csv(run / "gene_channel_losses.csv", gene_rows)
            selected = choose_maps(score_rows, config["scorers"], config["tie_atol"])
            _json(run / "selected_maps.json", selected)
            for name in (
                "optimizer_results.csv",
                "predictions.json",
                "input_bindings.json",
                "processed_frames.npz",
            ):
                bindings[f"archived_{name}"] = {
                    "path": (old / name).relative_to(ROOT).as_posix(),
                    "sha256": sha256(old / name),
                }
            _json(run / "input_bindings.json", bindings)
            frozen = [
                "fixed_maps.json",
                "coordinate_bridge.json",
                "coordinate_bridge_reconstruction.npz",
                "aggregation_diagnostics.json",
                "observed_fields.npz",
                "candidate_scores.csv",
                "gene_channel_losses.npz",
                "gene_channel_losses.csv",
                "selected_maps.json",
                "input_bindings.json",
            ]
            _json(run / "scores_frozen.json", {name: sha256(run / name) for name in frozen})
            logging.info(
                "PHASE2 all27 aggregate scores and4347 gene losses frozen "
                "before reading archived development errors"
            )
            errors = archived_errors(old, maps)
            evaluations, selections = evaluate_selections(selected, maps, errors)
            _csv(run / "candidate_development_errors.csv", evaluations)
            _csv(run / "per_annotation_development_errors.csv", errors)
            _csv(run / "selection_development_comparison.csv", selections)
            _json(
                run / "evaluation_bindings.json",
                {
                    name: sha256(old / name)
                    for name in ("per_annotation_errors.csv", "posthoc_endpoint_errors.csv")
                },
            )
            logging.info(
                "PHASE3 joined archived development errors by mapID; no map or feature changes"
            )
        _json(
            run / "resources.json",
            {
                "seconds": time.perf_counter() - started,
                "sampled_peak_rss_mib": monitor.peak / 2**20,
            },
        )
        _json(
            run / "status.json",
            {
                "execution": "PASS",
                "coordinate_bridge": "PASS",
                "new_algorithm_approved": False,
                "independent_validation": False,
                "historical_predictions_modified": False,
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
        print(json.dumps({"run": run.name, "selected": selected, "new_algorithm_approved": False}))
    except Exception as error:
        logging.exception("Molecular-information diagnostic stopped")
        _json(run / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        _json(
            run / "status.json",
            {"execution": "FAIL", "error": str(error), "new_algorithm_approved": False},
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
