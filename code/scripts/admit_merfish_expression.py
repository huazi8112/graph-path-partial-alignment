"""Validate complete provider count tables and export only explicitly allowed inputs."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sys
import time
import traceback
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256
from public_input_provenance import checked_path, provider_files, verify_source_contract

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import save_npz  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.merfish_table import TableRoles, parse_merfish_table  # noqa: E402
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/merfish_expression_input_roles_v1.json"


def _json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def frame_compatibility(
    coordinates: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64]
) -> dict[str, Any]:
    """Compare unmodified original coordinates with an extended frame; not semantic proof.

    Coordinates are (cells,2), axes increasing regular pixel-center arrays, all
    in provider units. Bounds use half a native pixel; no map/scale is fitted.
    """
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(coordinates) < 1
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Require nonempty finite original xy coordinates.")
    extents = []
    for axis in (x, y):
        if (
            axis.ndim != 1
            or len(axis) < 2
            or not np.isfinite(axis).all()
            or np.any(np.diff(axis) <= 0)
        ):
            raise ValueError("Frame axes must be finite, increasing pixel-center arrays.")
        spacing = np.diff(axis)
        if not np.allclose(spacing, spacing[0], rtol=1e-10, atol=1e-10):
            raise ValueError("Frame compatibility check requires uniform native axes.")
        extents.append([float(axis[0] - spacing[0] / 2), float(axis[-1] + spacing[0] / 2)])
    inside = np.all(
        (coordinates >= np.array(extents)[:, 0]) & (coordinates <= np.array(extents)[:, 1]), axis=1
    )
    return {
        "frame_extents_xy": extents,
        "coordinate_minimum_xy": coordinates.min(axis=0).tolist(),
        "coordinate_maximum_xy": coordinates.max(axis=0).tolist(),
        "cells_inside_frame": int(inside.sum()),
        "cells_outside_frame": int((~inside).sum()),
        "all_inside_frame": bool(inside.all()),
        "status": (
            "PASS for extent compatibility only"
            if inside.all()
            else "WARNING: frame link unresolved"
        ),
        "physical_unit": "unknown",
        "no_spatial_transform_fitted": True,
        "semantic_landmark_correspondence_proven": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    parser.add_argument("--prepared-root", type=Path, default=ROOT)
    parser.add_argument("--frame-root", type=Path)
    args = parser.parse_args()
    resources = args.resource_root.resolve()
    prepared = args.prepared_root.resolve()
    run = args.run_directory.resolve()
    if (
        not run.is_relative_to(prepared / "runs/quality")
        or (run / "input_admission_config.json").exists()
    ):
        raise ValueError("Use a fresh quality run inside the explicitly selected prepared root.")
    if not run.is_dir():
        raise ValueError("Allocate the quality output directory before admission.")
    input_roles = json.loads(CONFIG.read_text(encoding="utf-8"))
    provider_files(
        ROOT, resources, "merfish", [item["container_path"] for item in input_roles["table_roles"]]
    )
    source_identity = verify_source_contract(ROOT, "merfish")
    logging.basicConfig(
        filename=run / "input_admission.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8",
    )
    started = time.perf_counter()
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        _json(run / "input_admission_config.json", config)
        code_files = [ROOT / relative for relative in source_identity]
        code_files += [ROOT / "code/configs/public_input_source_identities.json"]
        _json(
            run / "input_admission_source_binding.json",
            {p.relative_to(ROOT).as_posix(): sha256(p) for p in code_files},
        )
        with zipfile.ZipFile(
            run / "input_admission_source.zip", "x", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in code_files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        output = run / "validated_inputs"
        output.mkdir()
        np.savez_compressed(
            output / "feature_ids.npz",
            genes=np.array(config["gene_columns"], dtype=str),
            blank_ids=np.array(config["blank_columns"], dtype=str),
        )
        summaries = []
        with ResourceMonitor() as monitor:
            for item in config["table_roles"]:
                path = checked_path(resources, item["container_path"])
                if sha256(path) != item["container_sha256"]:
                    raise ValueError(
                        "Provider container hash differs from the public scientific input contract."
                    )
                roles = TableRoles(
                    id_column=item["id_column"],
                    coordinate_columns=tuple(item["coordinate_columns"]),
                    gene_columns=tuple(config["gene_columns"]),
                    blank_columns=tuple(config["blank_columns"]),
                    excluded_columns=tuple(item["excluded_columns"]),
                )
                table = parse_merfish_table(path, roles)
                sample = item["sample"]
                count_path = output / f"{sample}_gene_counts.npz"
                blank_path = output / f"{sample}_blank_counts.npz"
                save_npz(count_path, table.gene_counts, compressed=True)
                save_npz(blank_path, table.blank_counts, compressed=True)
                rows_path = output / f"{sample}_rows.npz"
                np.savez_compressed(
                    rows_path,
                    coordinates=table.coordinates,
                    provider_index_text=table.cell_id_tokens,
                    row_ids=np.array(
                        [f"{sample}_row_{i:09d}" for i in range(len(table.coordinates))], dtype=str
                    ),
                )
                if args.frame_root is None:
                    checked = {
                        "status": "NOT RUN",
                        "reason": (
                            "Density-frame resource not supplied; " "coordinates/counts unchanged."
                        ),
                        "semantic_landmark_correspondence_proven": False,
                    }
                else:
                    frame_path = checked_path(args.frame_root, item["frame_path"])
                    with np.load(frame_path, allow_pickle=False) as frame:
                        checked = frame_compatibility(table.coordinates, frame["x"], frame["y"])
                summaries.append(
                    {
                        "side": item["side"],
                        "sample": sample,
                        "container_path": item["container_path"],
                        "container_sha256": item["container_sha256"],
                        "original_coordinate_columns": item["coordinate_columns"],
                        "excluded_derived_columns": item["excluded_columns"],
                        "diagnostics": table.diagnostics,
                        "frame_compatibility": checked,
                        "outputs": {
                            p.relative_to(prepared).as_posix(): sha256(p)
                            for p in (count_path, blank_path, rows_path)
                        },
                    }
                )
                logging.info(
                    "Validated %s all rows; no feature selection, alignment or annotation access",
                    sample,
                )
                del table
        _json(run / "input_admission_summary.json", summaries)
        resources = {
            "seconds": time.perf_counter() - started,
            "sampled_peak_rss_mib": monitor.peak / 2**20,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        }
        _json(run / "input_admission_resources.json", resources)
        # Existing accepted raw sources may also be referenced through a manifest.
        # Keep the original mixed containers in quarantine, never copy derived
        # columns into the separately validated coordinate/count views.
        registry = prepared / "data/raw/merfish/pair_s2r3_s2r2"
        registry.mkdir(parents=True, exist_ok=True)
        manifest = registry / "source_manifest.json"
        _json(
            manifest,
            {
                "dataset": "MERFISH BrainReceptorShowcase Slice2 Replicate3 to Replicate2",
                "provider_record": "https://zenodo.org/records/8384019",
                "record_kind": (
                    "Provider-published mixed tables; explicit original-coordinate/count views"
                ),
                "vendor_original_cell_by_gene_independently_matched": False,
                "index_identity": (
                    "Opaque provider text plus unique internal file-row IDs; "
                    "no cross-slice identity truth"
                ),
                "spatial_unit": "unknown provider units",
                "gene_features": len(config["gene_columns"]),
                "blank_controls": len(config["blank_columns"]),
                "normalization": "None",
                "run": run.relative_to(prepared).as_posix(),
                "clean_inputs": output.relative_to(prepared).as_posix(),
                "feature_ids_sha256": sha256(output / "feature_ids.npz"),
                "tables": summaries,
                "historical_alignment_coordinates_used": False,
                "landmarks_used": False,
                "algorithm_performance_evaluated": False,
                "redistribution_rights_certified": False,
            },
        )
        shutil.copy2(CONFIG, output / "column_roles.json")
        _json(
            run / "input_admission_status.json",
            {
                "counts_and_coordinate_views": "PASS",
                "frame_extent_compatibility": (
                    all(r["frame_compatibility"]["all_inside_frame"] for r in summaries)
                    if args.frame_root is not None
                    else None
                ),
                "frame_check_executed": args.frame_root is not None,
                "original_biological_cell_ids_independently_validated": False,
                "algorithm_run": False,
                "source_manifest": manifest.relative_to(prepared).as_posix(),
            },
        )
        print(
            json.dumps(
                {
                    "input_admission": "PASS",
                    "tables": [{"sample": r["sample"], **r["diagnostics"]} for r in summaries],
                    **resources,
                }
            )
        )
    except Exception as error:
        logging.exception("Input admission failed; keep original containers and partial outputs")
        _json(
            run / "input_admission_status.json",
            {
                "counts_and_coordinate_views": "FAIL",
                "error": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
