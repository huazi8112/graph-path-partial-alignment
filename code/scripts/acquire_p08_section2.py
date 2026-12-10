"""P08-2 authorized raw acquisition and input checks; no alignment or preprocessing."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import shutil
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, project_root

SOURCE = (
    "https://www.10xgenomics.com/datasets/"
    "mouse-brain-serial-section-2-sagittal-anterior-1-standard-1-1-0"
)
# Exact URLs and MD5 values read from the official P08-1 structured file list.
FILES = [
    (
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2_filtered_feature_bc_matrix.h5",
        19297326,
        "dff890199474a4a9fb0db96957a2e6da",
    ),
    (
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2_spatial.tar.gz",
        9419331,
        "73d403f4984d8a4e29149ff5fb34cc0a",
    ),
    (
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2_web_summary.html",
        7947627,
        "5868761aa6edd814bde8ad2613f6cf21",
    ),
    (
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2/"
        "V1_Mouse_Brain_Sagittal_Anterior_Section_2_metrics_summary.csv",
        972,
        "0a50abe6985f506a454278d7bfdb031c",
    ),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, value: Any) -> None:
    """Write a new evidence file exclusively; never replace previous evidence."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def digest(path: Path, algorithm: str = "sha256") -> str:
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download(spec: tuple[str, int, str], target: Path, attempts: Path) -> dict[str, Any]:
    """Stream exact authorized URL; at most two attempts, retain every partial file."""
    url, size, expected_md5 = spec
    name = url.rsplit("/", 1)[1]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in (1, 2):
        partial = target / f"{name}.attempt_{attempt:03d}.part"
        record: dict[str, Any] = {"url": url, "attempt": attempt, "started_at": now()}
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with opener.open(request, timeout=45) as response:
                record.update(
                    status=response.status,
                    final_url=response.url,
                    headers=dict(response.headers.items()),
                )
                if response.status != 200 or response.url.split("/", 3)[2] != "cf.10xgenomics.com":
                    raise ValueError("Unexpected response status or redirect host")
                with partial.open("xb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
            record.update(
                bytes=partial.stat().st_size,
                md5=digest(partial, "md5"),
                sha256=digest(partial),
                completed_at=now(),
            )
            valid = record["bytes"] == size and record["md5"] == expected_md5
            record.update(valid=valid, official_bytes=size, official_md5=expected_md5)
            save(attempts / f"{name}.attempt_{attempt:03d}.json", record)
            if not valid:
                raise ValueError(f"Integrity mismatch for {name}; retained invalid partial")
            final = target / name
            if final.exists():
                raise FileExistsError(final)
            partial.rename(final)
            record["path"] = final.name
            print(json.dumps({"downloaded": name, "bytes": size, "md5_pass": True}), flush=True)
            return record
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            record.update(error_type=type(error).__name__, error=str(error), ended_at=now())
            if isinstance(error, urllib.error.HTTPError):
                record.update(status=error.code, headers=dict(error.headers.items()))
            save(attempts / f"{name}.attempt_{attempt:03d}.error.json", record)
            if attempt == 2:
                raise
            time.sleep(10)  # One bounded backoff; do not change network configuration.
    raise RuntimeError("No valid download")


def checked_member(name: str) -> str:
    """Reject absolute, traversal and Windows-ambiguous archive member paths."""
    path = PurePosixPath(name)
    if not name or "\\" in name or ":" in name or path.is_absolute():
        raise ValueError(f"Unsafe archive member: {name!r}")
    if any(part in ("..", ".") or part.endswith((".", " ")) for part in name.split("/") if part):
        raise ValueError(f"Ambiguous archive member: {name!r}")
    return str(path)


def extract(archive: Path, directory: Path, audit: Path) -> dict[str, Any]:
    """Inspect every member before manually extracting any regular file."""
    members_report = []
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        seen: set[str] = set()
        for member in members:
            normalized = checked_member(member.name)
            if normalized.casefold() in seen or not (member.isfile() or member.isdir()):
                raise ValueError(f"Duplicate/link/special archive member: {member.name}")
            seen.add(normalized.casefold())
            members_report.append(
                {
                    "name": member.name,
                    "bytes": member.size,
                    "kind": "file" if member.isfile() else "directory",
                }
            )
        total = sum(member.size for member in members)
        if len(members) > 500 or total > 256 * 1024**2:
            raise ValueError("Unexpected archive resource size; no extraction")
        save(audit / "archive_members.json", {"members": members_report, "total_bytes": total})
        extracted = []
        for member in members:
            dest = directory / checked_member(member.name)
            if not dest.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Archive path escaped acquisition directory")
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise ValueError("Unreadable regular member")
            with source, dest.open("xb") as stream:
                shutil.copyfileobj(source, stream)
            if dest.stat().st_size != member.size:
                raise ValueError("Extracted byte count differs")
            extracted.append(
                {
                    "path": dest.relative_to(directory).as_posix(),
                    "bytes": member.size,
                    "sha256": digest(dest),
                }
            )
    return {"member_count": len(members), "extracted_bytes": total, "files": extracted}


def inspect_h5(path: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    """Inspect 10x CSC counts without normalization, densification or alteration."""
    import h5py  # type: ignore[import-untyped]
    import numpy as np

    structure = []
    with h5py.File(path, "r") as h5:
        h5.visititems(
            lambda name, obj: structure.append(
                {"name": name, "shape": list(obj.shape), "dtype": str(obj.dtype)}
                if isinstance(obj, h5py.Dataset)
                else {"name": name, "group": True}
            )
        )
        matrix = h5["matrix"]
        shape = [int(x) for x in matrix["shape"][:]]
        values, indices, pointers = matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]

        def texts(dataset: Any) -> list[str]:
            return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in dataset[:]]

        genes = texts(matrix["features/id"])
        symbols = texts(matrix["features/name"])
        barcodes = texts(matrix["barcodes"])
        if not (
            len(shape) == 2
            and len(genes) == shape[0]
            and len(barcodes) == shape[1]
            and len(pointers) == shape[1] + 1
            and pointers[0] == 0
            and pointers[-1] == len(values) == len(indices)
            and np.all(np.diff(pointers) >= 0)
            and np.all(indices >= 0)
            and np.all(indices < shape[0])
            and np.isfinite(values).all()
            and np.all(values >= 0)
            and np.issubdtype(values.dtype, np.integer)
            and len(set(genes)) == len(genes)
            and all(genes)
            and len(set(barcodes)) == len(barcodes)
            and all(barcodes)
        ):
            raise ValueError("Invalid H5 matrix/counts/identity structure")
        sorted_unique = all(
            np.all(np.diff(indices[pointers[i] : pointers[i + 1]]) > 0) for i in range(shape[1])
        )
        if not sorted_unique:
            raise ValueError("Noncanonical CSC indices; do not merge or reorder")
        metadata = {}
        for key in ("feature_type", "genome"):
            metadata[key] = (
                sorted(set(texts(matrix[f"features/{key}"]))) if key in matrix["features"] else None
            )
        report = {
            "structure": structure,
            "shape_genes_by_spots": shape,
            "nnz": len(values),
            "counts_dtype": str(values.dtype),
            "min_stored_count": int(values.min()),
            "max_stored_count": int(values.max()),
            "sum_counts": int(values.sum(dtype=np.int64)),
            "canonical_csc": sorted_unique,
            "duplicate_gene_ids": len(genes) - len(set(genes)),
            "duplicate_gene_symbols": len(symbols) - len(set(symbols)),
            "duplicate_barcodes": len(barcodes) - len(set(barcodes)),
            "gene_order_sha256": hashlib.sha256(json.dumps(genes).encode()).hexdigest(),
            "barcode_order_sha256": hashlib.sha256(json.dumps(barcodes).encode()).hexdigest(),
            **metadata,
        }
    return report, genes, barcodes


def inspect_spatial(directory: Path, barcodes: list[str]) -> dict[str, Any]:
    """Report full-resolution pixel row/column and exact barcode joins, not cross-slice truth."""
    import numpy as np
    from PIL import Image

    spatial = directory / "spatial"
    rows = list(csv.reader((spatial / "tissue_positions_list.csv").open(newline="")))
    if any(len(row) != 6 for row in rows):
        raise ValueError("Unexpected coordinate schema")
    ids = [row[0] for row in rows]
    numeric = np.array([[float(x) for x in row[1:]] for row in rows])
    duplicate = len(ids) - len(set(ids))
    missing = sorted(set(barcodes) - set(ids))
    extra = sorted(set(ids) - set(barcodes))
    scales = json.loads((spatial / "scalefactors_json.json").read_text())
    if not all(np.isfinite(x) and x > 0 for x in scales.values()):
        raise ValueError("Invalid spatial scale metadata")
    images = {}
    for path in spatial.iterdir():
        if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                images[path.name] = {"size_width_height": list(image.size), "mode": image.mode}
    lookup = {row[0]: row for row in rows}
    in_tissue_h5 = sum(int(lookup[x][1]) == 1 for x in barcodes if x in lookup)
    result = {
        "coordinate_schema": [
            "barcode",
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        ],
        "coordinate_units": "full-resolution pixels; array indices dimensionless",
        "coordinate_records": len(rows),
        "matched_h5_barcodes": len(set(barcodes) & set(ids)),
        "h5_without_coordinates": missing,
        "spatial_not_in_h5": extra,
        "duplicate_spatial_barcodes": duplicate,
        "nonfinite_numeric_cells": int((~np.isfinite(numeric)).sum()),
        "invalid_tissue_flags": int((~np.isin(numeric[:, 0], [0, 1])).sum()),
        "spatial_off_tissue_count": int((numeric[:, 0] == 0).sum()),
        "h5_in_tissue_count": in_tissue_h5,
        "h5_off_tissue_count": len(barcodes) - in_tissue_h5,
        "negative_pixel_coordinates": int((numeric[:, 3:] < 0).any(axis=1).sum()),
        "scalefactors": scales,
        "images": images,
    }
    for name, scale in [
        ("tissue_hires_image.png", "tissue_hires_scalef"),
        ("tissue_lowres_image.png", "tissue_lowres_scalef"),
    ]:
        if name not in images or scale not in scales:
            raise ValueError("Required tissue image/scale missing")
        width, height = images[name]["size_width_height"]
        selected = (
            np.array([[float(lookup[x][4]), float(lookup[x][5])] for x in barcodes if x in lookup])
            * scales[scale]
        )
        images[name]["h5_centers_outside_image"] = int(
            (
                (selected[:, 0] < 0)
                | (selected[:, 0] >= height)
                | (selected[:, 1] < 0)
                | (selected[:, 1] >= width)
            ).sum()
        )
    if duplicate or missing or result["nonfinite_numeric_cells"] or result["invalid_tissue_flags"]:
        raise ValueError("Spatial identity or numeric validation failed")
    return result


def main() -> None:
    root = project_root()
    prepare_runtime(root)
    sys.path.insert(0, str(root / "code/src"))
    from paper2_alignment.run_paths import resolve_project_path

    audit = new_artifact_directory(root, "quality", "p08_mouse_section2_acquire")
    # A raw batch always uses a fresh exclusive directory, including failed batches.
    raw_parent = root / "data/raw/mouse_brain/section_2"
    raw = raw_parent / f"acquisition_{audit.name.rsplit('_', 1)[1]}"
    while raw.exists():
        audit = new_artifact_directory(root, "quality", "p08_mouse_section2_acquire")
        raw = raw_parent / f"acquisition_{audit.name.rsplit('_', 1)[1]}"
    raw.mkdir(parents=True)
    attempts = audit / "network_attempts"
    attempts.mkdir()
    shutil.copyfile(__file__, audit / "acquisition_source.py")
    save(
        audit / "environment.json",
        {
            "python": sys.version,
            "packages": {p: importlib.metadata.version(p) for p in ("numpy", "h5py", "Pillow")},
            "network": "request-level direct; no system configuration changes",
        },
    )
    manifest: dict[str, Any] = {
        "dataset": "Mouse Brain Serial Section 2 (Sagittal-Anterior)",
        "sample_id": "V1_Mouse_Brain_Sagittal_Anterior_Section_2",
        "official_page": SOURCE,
        "license": "CC BY 4.0",
        "created_at": now(),
        "original_files": [],
        "audit_directory": audit.relative_to(root).as_posix(),
    }
    try:
        print("OUTPUT " + str(raw.relative_to(root)), flush=True)
        for spec in FILES:
            record = download(spec, raw, attempts)
            record["path"] = (raw / record["path"]).relative_to(root).as_posix()
            manifest["original_files"].append(record)
        save(raw / "source_manifest.json", manifest)
        archived = extract(raw / FILES[1][0].rsplit("/", 1)[1], raw, audit)
        save(audit / "extraction.json", archived)
        h5, genes, barcodes = inspect_h5(raw / FILES[0][0].rsplit("/", 1)[1])
        save(audit / "h5_validation.json", h5)
        spatial = inspect_spatial(raw, barcodes)
        save(audit / "spatial_association.json", spatial)
        old = root / "data/raw/mouse_brain/section_1"
        old_manifest = json.loads((old / "source_manifest.json").read_text(encoding="utf-8"))
        old_h5 = resolve_project_path(root, old_manifest["original_files"][0]["path"])
        previous, old_genes, old_barcodes = inspect_h5(old_h5)
        comparison = {
            "section1": previous,
            "section2": h5,
            "gene_order_identical": genes == old_genes,
            "shared_gene_ids": len(set(genes) & set(old_genes)),
            "section1_only_genes": sorted(set(old_genes) - set(genes)),
            "section2_only_genes": sorted(set(genes) - set(old_genes)),
            "same_spelling_barcodes": len(set(barcodes) & set(old_barcodes)),
            "barcode_intersection_is_not_cross_section_truth": True,
            "section1_reference_package": "NOT_CONFIRMED; H5 genome only",
            "section2_reference_package": (
                "mm10-2020-A from prior official web summary check; H5 genome separately recorded"
            ),
            "same_donor_same_specimen_adjacency_spacing": "NOT_CONFIRMED",
            "section1_file_sha256": digest(old_h5),
        }
        save(audit / "section_comparison.json", comparison)
        save(
            audit / "validation_result.json",
            {
                "status": "PASS",
                "completed_at": now(),
                "raw_directory": raw.relative_to(root).as_posix(),
                "no_preprocessing_or_alignment": True,
            },
        )
        print("VALIDATION PASS " + str(audit.relative_to(root)), flush=True)
    except Exception as error:
        save(
            audit / "failure.json",
            {
                "status": "FAIL",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "verified_downloads": manifest["original_files"],
                "ended_at": now(),
            },
        )
        print("FAILED " + str(audit.relative_to(root)), flush=True)
        raise


if __name__ == "__main__":
    main()
