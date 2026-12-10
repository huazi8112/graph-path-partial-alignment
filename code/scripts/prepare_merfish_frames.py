"""Validate adopted density inputs or reconstruct centroids; bind evaluation references."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root
from workflow_initialization import digest, local_member, seal_directory


def prepare_frames(
    package: Path,
    resources: Path,
    prepared: Path,
    admission_run: str = "runs/quality/merfish_expression_acquisition_001",
    native_source: str = "provider",
) -> dict[str, Any]:
    """Prepare native arrays without fitting or decoding reference coordinates.

    The admitted coordinate views keep their provider row order. Additional
    reference NPY files are checked against immutable public identities and copied
    as inert bytes. They are decoded only by the downstream post-fit evaluator.
    Provider mode preserves exact adopted NPZ bytes and checks the centroid bridge.
    Explicit reconstruct mode uses the same declared kernel, but roundoff-level
    raster differences may change iterative endpoints; it is not provider-byte identity.
    Existing preparation outputs are never overwritten.
    """
    prepare_runtime(prepared)
    import numpy as np

    from verify_merfish_density_frame import bridge_metrics, expected_axes, reconstruct_density

    if native_source not in {"provider", "reconstruct"}:
        raise ValueError("Select the provider or reconstruct density mode explicitly.")

    roles = json.loads(
        (package / "code/configs/merfish_expression_input_roles_v1.json").read_text("utf-8")
    )
    pins = json.loads((package / "code/configs/merfish_frame_sources.json").read_text("utf-8"))
    admission = local_member(prepared, admission_run)
    status = json.loads((admission / "input_admission_status.json").read_text("utf-8"))
    if status["counts_and_coordinate_views"] != "PASS":
        raise ValueError("Public original coordinate/count admission must pass first.")
    summary = json.loads((admission / "input_admission_summary.json").read_text("utf-8"))
    for item in summary:
        for relative, expected in item["outputs"].items():
            if digest(local_member(prepared, relative)) != expected:
                raise ValueError("An admitted coordinate/count export changed.")
    # Check all inputs and all output collisions before writing a scientific array.
    inputs = []
    for item in roles["table_roles"]:
        path = admission / f"validated_inputs/{item['sample']}_rows.npz"
        with np.load(path, allow_pickle=False) as raw:
            coordinates = np.asarray(raw["coordinates"], dtype=np.float64)
        target = local_member(prepared, item["frame_path"])
        if target.exists():
            raise FileExistsError("A native density frame already exists.")
        inputs.append((item, path, coordinates, target))
    references = []
    for item in pins["files"]:
        source = local_member(resources, item["path"])
        if source.stat().st_size != item["bytes"] or digest(source) != item["sha256"]:
            raise ValueError("Published structural-reference identity differs.")
        target = local_member(prepared, item["path"])
        if target.exists():
            raise FileExistsError("An evaluation reference already exists in prepared output.")
        references.append((item, source, target))
    provider_paths = {}
    if native_source == "provider":
        for item in pins["density_files"]:
            provider = local_member(resources, item["path"])
            if provider.stat().st_size != item["bytes"] or digest(provider) != item["sha256"]:
                raise ValueError("Published native density-frame identity differs.")
            provider_paths[item["side"]] = provider
        if set(provider_paths) != {row["side"] for row in roles["table_roles"]}:
            raise ValueError("The declared native density sides differ from admitted roles.")
    directory = prepared / "runs/quality/biological_reference_admission_001"
    binding = directory / "reference_use_binding.json"
    if binding.exists():
        raise FileExistsError("A reference-use binding already exists.")
    directory.mkdir(parents=True, exist_ok=True)
    raster = pins["raster"]
    frames = []
    for item, source, coordinates, target in inputs:
        if native_source == "provider":
            provider = provider_paths[item["side"]]
            with np.load(provider, allow_pickle=False) as original:
                x, y, image = original["x"], original["y"], original["I"]
            if image.ndim != 3 or image.shape[0] != 1:
                raise ValueError("Expected a single-channel native density frame.")
            density = image[0]
            check, _ = bridge_metrics(
                coordinates,
                x,
                y,
                density,
                dx=raster["dx"],
                expand=raster["expand"],
                blur=raster["blur"],
                axis_atol=raster["axis_atol"],
                pixel_atol=raster["pixel_atol"],
                relative_atol=raster["relative_l2_atol"],
            )
            if check["status"] != "PASS":
                raise ValueError("Provider native frame fails the fixed centroid bridge.")
        else:
            x, y = expected_axes(coordinates, raster["dx"], raster["expand"])
            density = reconstruct_density(coordinates, x, y, raster["dx"], raster["blur"])
            check = {"status": "centroid reconstruction only; not provider-byte identity"}
        target.parent.mkdir(parents=True, exist_ok=True)
        if native_source == "provider":
            shutil.copyfile(provider, target)
        else:
            np.savez_compressed(target, x=x, y=y, I=density[None, :, :])
        frames.append(
            {
                "side": item["side"],
                "path": target.relative_to(prepared).as_posix(),
                "source_rows_sha256": digest(source),
                "sha256": digest(target),
                "shape": list(density.shape),
                "cells": len(coordinates),
                "total_cell_weight": float(density.sum()),
                "native_density_mode": native_source,
                "centroid_bridge": check,
            }
        )
    for _, source, target in references:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    result = {
        "status": "PASS for identity and deterministic density reconstruction",
        "ordered_pairing_and_xy_convention_supported": True,
        "pairing_basis": pins["pairing_basis"],
        "reference_coordinates_decoded": False,
        "reference_point_count_declared": 13,
        "independent_anatomical_reannotation": False,
        "physical_unit_verified": False,
        "raster": raster,
        "native_density_mode": native_source,
        "admission_run": admission_run,
        "frames": frames,
        "references": pins["files"],
        "source_sha256": {
            "code/scripts/prepare_merfish_frames.py": digest(Path(__file__)),
            "code/scripts/verify_merfish_density_frame.py": digest(
                package / "code/scripts/verify_merfish_density_frame.py"
            ),
            "code/configs/merfish_frame_sources.json": digest(
                package / "code/configs/merfish_frame_sources.json"
            ),
        },
    }
    binding.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    seal_directory(directory)
    if not (admission / "sha256_manifest.json").exists():
        seal_directory(admission)
    return result


def main() -> None:
    """Prepare declared resources locally; no network, registration or OT solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument(
        "--admission-run", default="runs/quality/merfish_expression_acquisition_001"
    )
    parser.add_argument(
        "--native-density-source", choices=["provider", "reconstruct"], default="provider"
    )
    args = parser.parse_args()
    result = prepare_frames(
        project_root(),
        args.resource_root.resolve(),
        args.prepared_root.resolve(),
        args.admission_run,
        args.native_density_source,
    )
    print(json.dumps({"status": result["status"], "new_fits": 0}))


if __name__ == "__main__":
    main()
