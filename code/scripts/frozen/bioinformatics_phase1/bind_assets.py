"""Bind locally authorized sample metadata and seal Phase 1 inputs before measuring paths."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_glob as _frozen_glob  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import tarfile  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
from project_runtime import prepare_runtime, sha256  # noqa: E402
from workflow_initialization import verify_provider_inputs  # noqa: E402

prepare_runtime(ROOT)

import h5py  # type: ignore[import-untyped]  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

RAW = ROOT / "data/raw"
NATIVE = ROOT / "runs/quality/dlpfc_native_frame_001"
XENIUM = ROOT / "runs/quality/xenium_serial_input_intake_001"


def relative(path: Path) -> str:
    """Project-relative POSIX path."""
    return path.relative_to(ROOT).as_posix()


def dump(path: Path, value: object) -> None:
    """Create a machine-readable record without overwriting historical files."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def join_size(path: Path) -> str:
    """Get image width × height after validating that the raster loads."""
    with Image.open(_frozen_input(path)) as raster:
        raster.load()
        return f"{raster.width}x{raster.height}"


def add_coordinates(section: str, rows: Any, lattice: Any, ids: Any) -> str:
    """Freeze original metadata order, row references and integer array positions."""
    if lattice.shape != (len(rows), 2) or len(set(ids)) != len(rows):
        raise ValueError(f"Invalid array positions or spot IDs for {section}")
    if len(lattice) != len(np.unique(lattice, axis=0)):
        raise ValueError(f"Duplicate array positions for {section}")
    path = RUN / "coordinate_inputs" / f"{section}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, h5_rows=rows, array_row_col=lattice, observation_ids=ids)
    return relative(path)


def dlpfc(samples: list[dict[str, Any]], inputs: set[Path]) -> None:
    """Validate all six DLPFC donor, specimen-site, replicate and spot bindings."""
    native = {
        row["sample"]: row
        for row in json.loads((_frozen_input(NATIVE / "frame_binding.json")).read_text())
    }
    pairs = (
        ("Br8100", "151673", "151674", 0, "development"),
        ("Br5595", "151669", "151670", 0, "holdout_structural_endpoint"),
        ("Br5292", "151509", "151510", 300, "holdout_structural_endpoint"),
    )
    observed_donors = set()
    for donor, left, right, site, role in pairs:
        folder = RAW / "dlpfc" / f"pair_{left}_{right}"
        for replicate, section in enumerate((left, right), 1):
            source_h5 = folder / f"{section}_preprocessed.h5"
            with h5py.File(_frozen_input(source_h5), "r") as data:
                obs = data["obs"]
                subjects = obs["__categories/subject"].asstr()[:][obs["subject"][:]]
                if set(subjects) != {donor} or set(obs["position"][:]) != {site}:
                    raise ValueError(f"Donor or site mismatch for {section}")
                if set(obs["replicate"][:]) != {replicate}:
                    raise ValueError(f"Replicate mismatch for {section}")
                ids = obs["_index"].asstr()[:]
                lattice = np.column_stack((obs["array_row"][:], obs["array_col"][:]))
                rows = np.flatnonzero((obs["in_tissue"][:] == 1) & (obs["discard"][:] == 0))
            observed_donors.add(str(subjects[0]))
            path = add_coordinates(section, rows, lattice[rows], ids[rows].astype(str))
            inputs.add(source_h5)
            native_asset = native.get(section)
            values = dict(
                raw_image_path="missing",
                image_dimensions="missing",
                histology_availability="raw H&E and native pixel binding missing locally",
                spatial_scale="1 array pitch in screen; native image scale unavailable",
                native_coordinates="array indices in the input H5",
            )
            if native_asset:
                frame = NATIVE / native_asset["frame_artifact"]
                image = ROOT / native_asset["raw_image"]
                with np.load(_frozen_input(frame), allow_pickle=False) as record:
                    np.testing.assert_array_equal(record["h5_rows"], rows)
                    np.testing.assert_array_equal(record["array_row_col"], lattice[rows])
                if sha256(_frozen_input(frame)) != native_asset["frame_sha256"]:
                    raise ValueError(f"Native frame hash mismatch for {section}")
                if sha256(_frozen_input(image)) != native_asset["raw_image_sha256"]:
                    raise ValueError(f"Image hash mismatch for {section}")
                inputs.update((frame, image))
                inputs.update(_frozen_glob(folder / "spatial" / section, "*"))
                values = dict(
                    raw_image_path=relative(image),
                    image_dimensions=join_size(image),
                    histology_availability="published H&E and verified native pixel binding",
                    spatial_scale=(
                        f"1 array pitch in screen; hires/fullres={native_asset['hires_scale']}; "
                        f"median pitch={native_asset['nearest_native_pitch_median_pixels']:.3f}px"
                    ),
                    native_coordinates=f"H5 array indices; hires x,y: {relative(frame)}",
                )
            domain_source = "none independently qualified; coordinate masks only"
            if donor == "Br8100":
                domain_source += (
                    "; historical exploratory model-assisted H&E boundary also archived"
                )
            samples.append(
                dict(
                    donor_id=donor,
                    specimen_id=f"{donor}_position_{site}um",
                    section_id=section,
                    platform="10x Visium human DLPFC",
                    **values,
                    coordinate_system="Visium hex lattice to x=col/2,y=sqrt(3)*row/2",
                    spot_cell_coordinates=path,
                    coordinate_count=len(rows),
                    graph_configuration="KNN5 union; exact lattice ties; fixed Euclidean weights",
                    path_domain_reference_source=domain_source,
                    landmark_reference_source="no eligible independent paired landmarks locally",
                    assignment=role,
                    path_screen="yes",
                    original_asset=relative(source_h5),
                )
            )
    if observed_donors != {donor for donor, *_ in pairs}:
        raise ValueError("The three DLPFC donor assignments were not confirmed.")


def mouse(samples: list[dict[str, Any]], inputs: set[Path]) -> None:
    """Bind Mouse Brain H5 barcodes to published tissue positions in their input order."""
    for section in ("section_1", "section_2"):
        folder = RAW / "mouse_brain" / section
        accession = folder if section == "section_1" else folder / "acquisition_001"
        spatial = (
            folder / "spatial" if section == "section_1" else folder / "acquisition_002/spatial"
        )
        (raw_h5,) = _frozen_glob(accession, "*.h5")
        positions = spatial / "tissue_positions_list.csv"
        with _frozen_input(positions).open(newline="", encoding="utf-8") as stream:
            by_barcode = {
                str(row[0]): tuple(map(int, row[1:]))
                for row in csv.reader(stream)
                if row[0] != "barcode"
            }
        with h5py.File(_frozen_input(raw_h5), "r") as h5:
            barcodes = h5["matrix/barcodes"].asstr()[:].astype(str)
        metadata = np.asarray([by_barcode[barcode] for barcode in barcodes], dtype=np.int64)
        rows = np.flatnonzero(metadata[:, 0] == 1)
        path = add_coordinates(section, rows, metadata[rows, 1:3], barcodes[rows])
        scale = spatial / "scalefactors_json.json"
        hires = float(json.loads(_frozen_input(scale).read_text())["tissue_hires_scalef"])
        inputs.update((raw_h5, positions, scale))
        if section == "section_1":
            (spatial_tar,) = _frozen_glob(folder, "*_spatial.tar.gz")
            inputs.add(spatial_tar)
            with tarfile.open(_frozen_input(spatial_tar), "r:gz") as bundle:
                archived = bundle.extractfile("spatial/tissue_hires_image.png")
                assert archived is not None
                with archived, Image.open(archived) as image:
                    image.load()
                    dimensions = f"{image.width}x{image.height}"
            image_path = relative(spatial_tar) + "!spatial/tissue_hires_image.png"
        else:
            hires_image = spatial / "tissue_hires_image.png"
            image_path = relative(hires_image)
            dimensions = join_size(hires_image)
            inputs.add(hires_image)
        samples.append(
            dict(
                donor_id="not independently verified",
                specimen_id="public Visium sagittal-anterior series; animal identity unverified",
                section_id=section,
                platform="10x Visium mouse brain",
                raw_image_path=image_path,
                image_dimensions=dimensions,
                histology_availability="published H&E available",
                spatial_scale=f"1 array pitch in screen; hires/fullres={hires}",
                native_coordinates=relative(positions) + " (fullres pixel row/column)",
                coordinate_system="Visium hex lattice to x=col/2,y=sqrt(3)*row/2",
                spot_cell_coordinates=path,
                coordinate_count=len(rows),
                graph_configuration="Phase1 exact-distance-tie KNN5 union, fixed Euclidean weights",
                path_domain_reference_source="coordinate masks; no admitted independent P/S",
                landmark_reference_source="no eligible independent paired landmarks locally",
                assignment="technical_cross_tissue",
                path_screen="yes",
                original_asset=relative(raw_h5),
            )
        )


def diagnostics(samples: list[dict[str, Any]], inputs: set[Path]) -> None:
    """Audit stored natural control manifests and coordinate arrays without rescoring."""
    mosta = RAW / "mosta/embryo_e9_5_e10_5"
    source = mosta / "source_manifest.json"
    inputs.add(source)
    for ref in json.loads(_frozen_input(source).read_text())["files"]:
        path = ROOT / ref["path"]
        with h5py.File(_frozen_input(path), "r") as h5:
            xy = h5[ref["coordinates_key"]][:]
        assert xy.shape == tuple(ref["coordinate_shape"])
        assert np.isfinite(xy).all()
        assert (
            hashlib.sha256(np.ascontiguousarray(xy).tobytes()).hexdigest()
            == ref["coordinate_array_sha256"]
        )
        inputs.add(path)
        samples.append(
            dict(
                donor_id="animal identity not separately registered",
                specimen_id=path.name.split(".MOSTA")[0],
                section_id=path.name.split(".MOSTA")[0],
                platform="Stereo-seq MOSTA",
                raw_image_path="no raw image registered in this input bundle",
                image_dimensions="not available",
                histology_availability="published region labels; no registered independent H&E P/S",
                spatial_scale="stored coordinate units; no physical calibration claimed",
                native_coordinates=f"{relative(path)}::obsm/spatial",
                coordinate_system="published x,y",
                spot_cell_coordinates=f"{relative(path)}::obsm/spatial",
                coordinate_count=len(xy),
                graph_configuration="archived MOSTA KNN5 union; fixed per-side scale",
                path_domain_reference_source="archived median coordinate windows",
                landmark_reference_source="published region labels; no registered paired landmarks",
                assignment="natural_negative_control",
                path_screen="archive_only",
                original_asset=relative(path),
            )
        )
    for section in ("Rep1", "Rep2"):
        path = XENIUM / "geometry_input" / f"{section}_native.npz"
        with np.load(_frozen_input(path), allow_pickle=False) as arr:
            count = len(arr["xy_um"])
            assert len(arr["cell_ids"]) == count and np.isfinite(arr["xy_um"]).all()
        original = next(_frozen_glob(XENIUM / "original", f"*{section}_cells.csv.gz"))
        inputs.update((path, original, XENIUM / "geometry_input/domain.json"))
        samples.append(
            dict(
                donor_id="single de-identified human tumor donor",
                specimen_id="same FFPE breast tumor block",
                section_id=section,
                platform="10x Xenium",
                raw_image_path="not acquired in registered input",
                image_dimensions="not available",
                histology_availability="published ROI geometry; raw histology not acquired",
                spatial_scale="cell centroid coordinates in um; ROI binding 0.2125 um/px",
                native_coordinates=relative(path),
                coordinate_system="slice-native unregistered x,y in um",
                spot_cell_coordinates=relative(path),
                coordinate_count=count,
                graph_configuration="archived five-neighbor diagnostic; no new solve",
                path_domain_reference_source="published SpatialData ROIs and separate anchors",
                landmark_reference_source="three public STalign pairs; historical scoring only",
                assignment="external_landmark_coverage_diagnostic",
                path_screen="archive_only",
                original_asset=relative(original),
            )
        )


def main() -> None:
    """Audit inputs, then write a SHA-256 commitment prior to shortest path screening."""
    (RUN / "coordinate_inputs").mkdir()
    records: list[dict[str, Any]] = []
    inputs: set[Path] = set()
    dlpfc(records, inputs)
    mouse(records, inputs)
    diagnostics(records, inputs)
    assert len(records) == 12 and sum(r["path_screen"] == "yes" for r in records) == 8
    columns = [
        "donor_id",
        "specimen_id",
        "section_id",
        "platform",
        "raw_image_path",
        "image_dimensions",
        "coordinate_system",
        "spatial_scale",
        "native_coordinates",
        "spot_cell_coordinates",
        "coordinate_count",
        "graph_configuration",
        "histology_availability",
        "path_domain_reference_source",
        "landmark_reference_source",
        "assignment",
        "path_screen",
        "original_asset",
    ]
    table = RUN / "sample_split_manifest.csv"
    with table.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    # Bind public provider identities and current submission sources for this new run.
    # Historic manuscript/checkpoint logs are intentionally not input prerequisites.
    provider_root = Path(os.environ.get("PAPER_PROVIDER_ROOT", str(_FROZEN.resource_root)))
    baseline = verify_provider_inputs(_FROZEN.package, provider_root)
    missing: list[str] = []
    inputs.update((NATIVE / "frame_binding.json", XENIUM / "intake_verification.json"))
    code = [
        ROOT / path.relative_to(_FROZEN.package)
        for path in (_FROZEN.package / "code").rglob("*")
        if path.is_file() and path.suffix.lower() in {".py", ".json", ".ps1", ".toml"}
    ]
    dump(
        RUN / "input_freeze.json",
        dict(
            sealed_at_utc=datetime.now(timezone.utc).isoformat(),
            binding_scope="fresh_public_reproduction_not_historical_manuscript",
            baseline_role="public_provider_input_identity",
            baseline_sha256=baseline,
            baseline_missing_at_start=missing,
            original_assets_and_history_sha256={
                relative(p): sha256(_frozen_input(p)) for p in sorted(inputs)
            },
            existing_code_and_config_sha256={relative(p): sha256(_frozen_input(p)) for p in code},
            new_screen_source_sha256={
                name: sha256(_frozen_input(RUN / name))
                for name in (
                    "bind_assets.py",
                    "screen_paths.py",
                    "experimental_preregistration_v1.md",
                    "baseline_matrix_v1.md",
                    "theorem_experiment_mapping.md",
                    "experiment_stop_rules.md",
                )
            },
            prepared_input_sha256={
                relative(p): sha256(_frozen_input(p))
                for p in [table, *sorted(_frozen_glob(RUN / "coordinate_inputs", "*.npz"))]
            },
        ),
    )
    print(
        f"Sealed {len(records)} sections, {len(inputs)} original assets and {len(code)} code files."
    )


if __name__ == "__main__":
    main()
