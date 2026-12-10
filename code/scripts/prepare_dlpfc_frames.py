"""Rebuild native DLPFC pixel frames from identity-checked public provider inputs."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root
from public_input_provenance import checked_path, file_sha256, provider_files

PACKAGE = project_root()
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.histology_landmark_readout import bind_hires_centers  # noqa: E402

SAMPLES = {"151673": "Br8100", "151674": "Br8100", "151669": "Br5595", "151670": "Br5595"}
LOG = logging.getLogger(__name__)


def read_positions(path: Path) -> dict[str, tuple[int, ...]]:
    """Read original six-column barcode/tissue/lattice/full-resolution-pixel rows."""
    positions: dict[str, tuple[int, ...]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) != 6 or not row[0] or row[0] in positions:
                raise ValueError("Expected unique native barcodes in six-column metadata.")
            values = tuple(int(value) for value in row[1:])
            if values[0] not in (0, 1) or min(values[1:]) < 0:
                raise ValueError("Invalid tissue flag or native position.")
            positions[row[0]] = values
    return positions


def bind_frame(sample: str, paths: dict[str, Path], output: Path, h5py: Any) -> dict[str, Any]:
    """Preserve H5 observation order; bind [x,y] hires pixels using official scalefactors.

    Only in-tissue, non-discarded rows are exported. Expression and anatomical
    labels do not enter the coordinate construction. Array row/column fields and
    native barcode suffix removal are independently checked against provider CSV.
    """
    positions = read_positions(paths["tissue_positions_list.txt"])
    scales = json.loads(paths["scalefactors_json.json"].read_text("utf-8"))
    with Image.open(paths[f"{sample}_tissue_hires_image.png"]) as image:
        size = image.size
    with h5py.File(paths[f"{sample}_preprocessed.h5"], "r") as handle:
        obs = handle["obs"]
        original_ids = obs["_index"].asstr()[:]
        lattice = np.column_stack((obs["array_row"][:], obs["array_col"][:]))
        flags = obs["in_tissue"][:]
        eligible = (flags == 1) & (obs["discard"][:] == 0)
        h5_xy = handle["obsm/spatial"][:]
    barcodes = [key if key in positions else key.rsplit(".", 1)[0] for key in original_ids]
    reference = np.asarray([positions[barcode] for barcode in barcodes])
    if (
        len(set(barcodes)) != len(barcodes)
        or not np.array_equal(reference[:, 1:3], lattice)
        or not np.array_equal(reference[:, 0], flags)
    ):
        raise ValueError("Barcode, array or tissue flag mismatch: " + sample)
    rows = np.flatnonzero(eligible)
    centers = bind_hires_centers(
        [barcodes[i] for i in rows], lattice[rows], positions, scales["tissue_hires_scalef"], size
    )
    independent: NDArray[np.float64] = np.asarray(
        [positions[barcodes[i]][3:] for i in rows], dtype=float
    )[:, ::-1]
    np.testing.assert_array_equal(centers, independent * scales["tissue_hires_scalef"])
    lowres_delta = np.linalg.norm(
        h5_xy[rows] - independent * scales["tissue_lowres_scalef"], axis=1
    )
    nearest, _ = cKDTree(centers).query(centers, k=2)
    artifact = output / f"{sample}_native_frame.npz"
    with artifact.open("xb") as handle:
        np.savez_compressed(
            handle,
            h5_rows=rows,
            xy_hires=centers,
            array_row_col=lattice[rows],
            barcode=np.asarray(barcodes)[rows],
            h5_id=original_ids.astype(str)[rows],
        )
    return {
        "sample": sample,
        "donor": SAMPLES[sample],
        "status": "PASS",
        "h5_rows_joined": len(barcodes),
        "eligible_rows": len(rows),
        "publisher_positions": len(positions),
        "native_image_size_wh": list(size),
        "hires_scale": scales["tissue_hires_scalef"],
        "lowres_scale": scales["tissue_lowres_scalef"],
        "nearest_native_pitch_median_pixels": float(np.median(nearest[:, 1])),
        "hires_center_bounds": [centers.min(axis=0).tolist(), centers.max(axis=0).tolist()],
        "h5_vs_documented_lowres_pixel_median_difference": float(np.median(lowres_delta)),
        "h5_vs_documented_lowres_pixel_max_difference": float(lowres_delta.max()),
        "frame_artifact": artifact.name,
        "frame_sha256": file_sha256(artifact),
    }


def prepare_frames(resources: Path, output: Path) -> list[dict[str, Any]]:
    """Create new native-frame files; reject altered provider bytes and existing outputs."""
    if output.exists():
        raise FileExistsError("Native-frame output already exists.")
    records = provider_files(PACKAGE, resources, "dlpfc")
    h5py = importlib.import_module("h5py")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for sample in SAMPLES:
        selected = [
            row
            for row in records
            if sample in Path(row["path"]).name or sample in Path(row["path"]).parts
        ]
        paths = {Path(row["path"]).name: checked_path(resources, row["path"]) for row in selected}
        result = bind_frame(sample, paths, output, h5py)
        image = next(row for row in selected if row["path"].endswith("_tissue_hires_image.png"))
        result.update(raw_image=image["path"], raw_image_sha256=image["sha256"])
        results.append(result)
        LOG.info("Bound native frame %s (%d eligible rows)", sample, result["eligible_rows"])
    for name, value in {
        "frame_binding.json": results,
        "input_binding.json": {row["path"]: row["sha256"] for row in records},
        "status.json": {"pixel_frames": "PASS", "anatomical_path_domains": "not inferred"},
    }.items():
        with (output / name).open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
    with (output / "sha256_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(
            {
                path.name: file_sha256(path)
                for path in sorted(output.iterdir())
                if path.name != "sha256_manifest.json"
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    return results


def main() -> int:
    """Run explicitly selected public inputs without downloading or modifying them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = prepare_frames(args.resource_root.resolve(), args.output.resolve())
    print(json.dumps({"status": "PASS", "frames": len(results)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
