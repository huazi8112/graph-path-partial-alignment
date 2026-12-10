"""Bind the published Mouse Brain section without acquisition or approval records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paper2_alignment.natural_pair_inputs import NaturalSliceMetadata
from paper2_alignment.p07_inputs import RawSlice, read_raw_slice
from public_input_provenance import checked_path, provider_files


def public_mouse_manifest(package: Path, resources: Path) -> dict[str, Any]:
    """Verify the four exact published containers/metadata needed by the raw reader."""
    folder = "data/raw/mouse_brain/section_1/"
    names = [
        "V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5",
        "V1_Mouse_Brain_Sagittal_Anterior_spatial.tar.gz",
        "spatial/scalefactors_json.json",
        "spatial/tissue_positions_list.csv",
    ]
    records = provider_files(package, resources, "mouse_brain", [folder + n for n in names])
    by_path = {r["path"]: r for r in records}
    originals = [by_path[folder + name] for name in names[:2]]
    spatial = [{**by_path[folder + name], "member": name} for name in names[2:]]
    return {
        "record_kind": "Exact public provider inputs; no acquisition history asserted",
        "sample_id": "V1_Mouse_Brain_Sagittal_Anterior",
        "original_files": originals,
        "extracted_spatial_metadata": spatial,
    }


def read_public_mouse(package: Path, resources: Path) -> tuple[RawSlice, dict[str, Any]]:
    """Read canonical integer counts/ordered coordinates using the public identity set."""
    manifest = public_mouse_manifest(package, resources)
    folder = checked_path(resources, "data/raw/mouse_brain/section_1")
    return read_raw_slice(folder, manifest=manifest), manifest


def read_public_mouse_pair(package: Path, resources: Path) -> list[NaturalSliceMetadata]:
    """Read both published section identities/positions using the existing strict parser."""
    from paper2_alignment.natural_pair_inputs import read_metadata

    first = "data/raw/mouse_brain/section_1/"
    second = "data/raw/mouse_brain/section_2/"
    paths = [
        (
            first + "V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5",
            first + "spatial/tissue_positions_list.csv",
        ),
        (
            second + "acquisition_001/V1_Mouse_Brain_Sagittal_Anterior_Section_2_"
            "filtered_feature_bc_matrix.h5",
            second + "acquisition_002/spatial/tissue_positions_list.csv",
        ),
    ]
    rows = provider_files(package, resources, "mouse_brain", [p for pair in paths for p in pair])
    by_path = {r["path"]: r for r in rows}
    result = []
    for index, (h5, positions) in enumerate(paths, 1):
        binding = {
            "sample_id": Path(h5).name.removesuffix("_filtered_feature_bc_matrix.h5"),
            "h5": h5,
            "h5_sha256": by_path[h5]["sha256"],
            "positions": positions,
            "positions_sha256": by_path[positions]["sha256"],
        }
        result.append(
            read_metadata(resources, None, {}, f"Section {index}", public_binding=binding)
        )
    return result
