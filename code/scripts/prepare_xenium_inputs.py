"""Bind the two public Xenium native frames, path domain and separate reference."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pickletools
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, TypeAlias
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

from project_runtime import project_root, sha256
from public_input_provenance import checked_path
from workflow_initialization import seal_directory

ROOT = project_root()
sys.path.insert(0, str(ROOT / "code/src"))

from paper2_alignment.anatomical_path_exposure import inside_ring  # noqa: E402

FloatArray: TypeAlias = NDArray[np.float64]
PIXEL_SIZE_UM = 0.2125
RASTER_STEP_UM = 30.0
SAMPLES = ("Rep1", "Rep2")
PUBLISHED_BOX_SHA256 = "60612eaba68167971a71042bfda975e4ee8f85dc98f6dd6658515c4f6a833a64"
PUBLISHED_REFERENCE_SHA256 = {
    "Rep1": "e1e126b3ea71f5626a862d3c66d93ad946e32c4703f07bcd94a38faed11cb2e3",
    "Rep2": "2e8143bc31ac154c04c8d6dfe67df37877aacdee8cdc7216beb34994dea6312e",
}


def coordinate_digest(points: FloatArray) -> str:
    """Bind exact published coordinates without embedding observation values in source."""
    return hashlib.sha256(np.asarray(points, dtype="<f8").tobytes(order="C")).hexdigest()


def read_inline_zarr(archive: ZipFile, shape: str, field: str) -> NDArray[Any]:
    """Read one allowlisted, uncompressed Blosc chunk of the supplied Zarr v2."""
    key = f"sandbox.zarr/shapes/{shape}/{field}"
    meta = json.loads(archive.read(f"{key}/.zarray"))
    dims = tuple(meta["shape"])
    dtype = np.dtype(meta["dtype"])
    if (
        list(dims) != meta["chunks"]
        or meta["compressor"]["id"] != "blosc"
        or meta["filters"] is not None
        or meta["order"] != "C"
        or dtype.str not in {"<f8", "<i8"}
    ):
        raise ValueError(f"Unsupported coordinate chunk metadata for {key}.")
    chunk = archive.read(f"{key}/" + "/".join("0" for _ in dims))
    _, _, flags, typesize, plain_len, _, compressed_len = struct.unpack("<BBBBIII", chunk[:16])
    if (
        not flags & 2
        or typesize != dtype.itemsize
        or plain_len != int(np.prod(dims)) * typesize
        or plain_len + 16 != compressed_len
        or compressed_len != len(chunk)
    ):
        raise ValueError(f"Expected a Blosc memcpy chunk for {key}.")
    return np.frombuffer(chunk[16:], dtype=dtype).reshape(dims)


def read_published_points(path: Path, sample: str) -> FloatArray:
    """Decode the published object NPY's six float literals without executing pickle."""
    with path.open("rb") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError(f"Unexpected NPY version for {sample}.")
        dims, _, dtype = np.lib.format.read_array_header_1_0(stream)
        if dims != () or not dtype.hasobject:
            raise ValueError(f"Unexpected landmark container for {sample}.")
        ops = list(pickletools.genops(stream.read()))
    labels = [arg for op, arg, _ in ops if op.name == "BINUNICODE" and arg in ("0", "1", "2")]
    values = [
        struct.unpack("<d", arg)[0]
        for op, arg, _ in ops
        if op.name == "SHORT_BINBYTES" and isinstance(arg, bytes) and len(arg) == 8
    ]
    points = np.asarray(values, dtype=np.float64).reshape(3, 2)
    if labels != ["0", "1", "2"] or coordinate_digest(points) != PUBLISHED_REFERENCE_SHA256[sample]:
        raise ValueError(f"Static float literals do not reproduce the author display for {sample}.")
    return points


def similarity(moving: FloatArray, reference: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Estimate the documented non-reflecting similarity, in x/y pixel units."""
    fit = np.linalg.solve(np.column_stack((moving, np.ones(3))), reference)
    if np.linalg.det(fit[:2, :]) <= 0:
        raise ValueError("This pair does not satisfy the published non-reflection branch.")
    centered_x = moving - moving.mean(axis=0)
    centered_y = reference - reference.mean(axis=0)
    u, singular, vt = np.linalg.svd(centered_x.T @ centered_y)
    rotation = u @ vt
    if np.linalg.det(rotation) <= 0:
        raise ValueError("Unexpected reflection in the similarity fit.")
    linear = rotation * (singular.sum() / (centered_x**2).sum())
    shift = reference.mean(axis=0) - moving.mean(axis=0) @ linear
    return linear, shift


def read_native_csv(path: Path) -> tuple[NDArray[np.int64], FloatArray]:
    """Read ordered unique cell IDs and native x/y centroids in micrometers."""
    rows: list[int] = []
    points: list[tuple[float, float]] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for entry in csv.DictReader(stream):
            rows.append(int(entry["cell_id"]))
            points.append((float(entry["x_centroid"]), float(entry["y_centroid"])))
    ids = np.asarray(rows, dtype=np.int64)
    xy = np.asarray(points, dtype=np.float64)
    if not np.isfinite(xy).all() or len(np.unique(ids)) != len(ids) or len(ids) < 192:
        raise ValueError(f"Invalid native coordinate input: {path.name}")
    return ids, xy


def write_json(path: Path, data: Any) -> None:
    """Create a UTF-8 report without overwriting existing evidence."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def materialize_originals(inputs: dict[str, Path], original: Path) -> None:
    """Retain exact five small provider containers for downstream sealed readers.

    Existing byte-identical local originals are reused. A changed local file is
    never overwritten, and new copies use exclusive creation.
    """
    original.mkdir(parents=True, exist_ok=True)
    for name, source in inputs.items():
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("Xenium original names must be plain file names.")
        destination = original / name
        if not destination.resolve().is_relative_to(original.resolve()):
            raise ValueError("A local Xenium original escapes the selected intake.")
        if destination.exists():
            if sha256(destination) != sha256(source):
                raise ValueError("A local Xenium original differs from its bound provider input.")
            continue
        with source.open("rb") as incoming, destination.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        if sha256(destination) != sha256(source):
            raise ValueError("A newly materialized Xenium original changed during copying.")


def prepare(
    intake: Path, manifest: Path | None = None, resource_root: Path | None = None
) -> dict[str, Any]:
    """Bind and separate inputs. The geometry-only output contains no scoring labels."""
    manifest = manifest or ROOT / "code/configs/data_sources.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    records = [row for row in records if row["family"] == "xenium"]
    expected_names = {
        "sandbox.zarr.zip",
        *(f"Xenium_Breast_Cancer_{sample}_points.npy" for sample in SAMPLES),
        *(f"Xenium_FFPE_Human_Breast_Cancer_{sample}_cells.csv.gz" for sample in SAMPLES),
    }
    names = [Path(row["path"]).name for row in records]
    if len(names) != 5 or set(names) != expected_names:
        raise ValueError("The public manifest must bind all five distinct Xenium inputs.")
    intake = intake.resolve()
    if any(
        (intake / name).exists()
        for name in (
            "geometry_input",
            "reference_quarantine",
            "intake_verification.json",
            "sha256_manifest.json",
        )
    ):
        raise FileExistsError("Use a fresh Xenium intake without derived outputs or an old seal.")
    original = (intake / "original").resolve()
    if not original.is_relative_to(intake):
        raise ValueError("The original input directory escapes the selected intake.")
    inputs: dict[str, Path] = {}
    for row, name in zip(records, names, strict=True):
        path = (
            (original / name).resolve()
            if resource_root is None
            else checked_path(resource_root, row["path"])
        )
        if (
            (resource_root is None and not path.is_relative_to(original))
            or path.stat().st_size != row["bytes"]
            or sha256(path) != row["sha256"]
        ):
            raise ValueError(f"Broken intake identity for {name}.")
        inputs[name] = path
    anchors = {}
    with ZipFile(inputs["sandbox.zarr.zip"]) as archive:
        for sample in SAMPLES:
            name = f"xe_{sample.lower()}_lm"
            if not np.array_equal(read_inline_zarr(archive, name, "Index"), [0, 1, 2]):
                raise ValueError(f"Unexpected anchor IDs for {sample}.")
            anchors[sample] = read_inline_zarr(archive, name, "coords")
        box = read_inline_zarr(archive, "box", "coords")
    if coordinate_digest(box) != PUBLISHED_BOX_SHA256:
        raise ValueError("The decoded published polygon differs from the author notebook.")
    matrix, shift = similarity(anchors["Rep2"], anchors["Rep1"])
    path_rings = {
        "Rep1": PIXEL_SIZE_UM * box[:-1],
        "Rep2": PIXEL_SIZE_UM * ((box[:-1] - shift) @ np.linalg.inv(matrix)),
    }
    reference = {}
    certificate = {}
    native = {}
    for sample, ring in path_rings.items():
        ids, xy = read_native_csv(inputs[f"Xenium_FFPE_Human_Breast_Cancer_{sample}_cells.csv.gz"])
        native[sample] = (ids, xy)
        marks = read_published_points(inputs[f"Xenium_Breast_Cancer_{sample}_points.npy"], sample)
        reference[sample] = marks.tolist()
        minimum = np.linalg.norm(
            marks[:, None, :] - PIXEL_SIZE_UM * anchors[sample][None, :, :], axis=2
        ).min(axis=1)
        if np.any(minimum <= RASTER_STEP_UM):
            raise ValueError(
                "A prospective reference is within one raster step of a domain anchor."
            )
        certificate[sample] = {
            "native_cells": len(ids),
            "distinct_xy": len(np.unique(xy, axis=0)),
            "inside_nominal_domain": int(inside_ring(xy, ring).sum()),
            "native_xy_min_um": xy.min(axis=0).tolist(),
            "native_xy_max_um": xy.max(axis=0).tolist(),
            "minimum_distance_to_any_domain_anchor_per_landmark_um": minimum.tolist(),
        }

    intake.mkdir(parents=True, exist_ok=True)
    geometry = intake / "geometry_input"
    geometry.mkdir()
    for sample, (ids, xy) in native.items():
        np.savez_compressed(geometry / f"{sample}_native.npz", cell_ids=ids, xy_um=xy)
    write_json(
        geometry / "domain.json",
        {
            "scope": "published cross-platform common-area box, reconstructed in native frames",
            "unit": "um; native x/y",
            "rings": {sample: ring.tolist() for sample, ring in path_rings.items()},
            "rep2_to_rep1_domain_anchor_fit": {
                "convention": "pixel row-vector x @ linear + shift, mask mapping only",
                "linear": matrix.tolist(),
                "shift": shift.tolist(),
            },
        },
    )
    quarantine = intake / "reference_quarantine"
    quarantine.mkdir()
    write_json(
        quarantine / "reference_xy_um.json",
        {
            "source": "STalign tutorial original manually marked raster landmarks",
            "pair_keys": [0, 1, 2],
            "unit": "native x/y um",
            "used_for_geometry_or_fit": False,
            "points": reference,
        },
    )
    result = {
        "status": "pass_limited_single_specimen_coordinate_and_reference_intake",
        "two_native_frames_assay_micrometers_per_image_pixel": PIXEL_SIZE_UM,
        "coordinate_key_match_to_author_displays": True,
        "pickle_executed": False,
        "domain_fit_anchor_rms_um": float(
            PIXEL_SIZE_UM
            * np.sqrt(
                np.mean(np.sum((anchors["Rep2"] @ matrix + shift - anchors["Rep1"]) ** 2, axis=1))
            )
        ),
        "exposure_threshold_not_yet_tested": True,
        "sections": certificate,
        "reference_author_blinding_verified": False,
        "independent_specimen_count": 1,
    }
    write_json(intake / "intake_verification.json", result)
    materialize_originals(inputs, original)
    seal_directory(intake)
    return result


def main() -> None:
    """Prepare local inputs only; this command never downloads resources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--intake",
        required=True,
        type=Path,
        help="New intake directory; read five originals from original/ or --resource-root",
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "code/configs/data_sources.json")
    parser.add_argument("--resource-root", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.intake, args.manifest, args.resource_root), indent=2))


if __name__ == "__main__":
    main()
