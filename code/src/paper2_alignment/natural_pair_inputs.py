"""Natural-section input preparation; no solver, atlas labels or matching truth.

Private metadata/counts remain in generator outputs. Predictor inputs contain
anonymous rows, training-only expression, array coordinates, capacities and m.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from .p07_inputs import file_hash, log_expression, source_gene_order
from .run_paths import resolve_project_path


def hash_order(values: tuple[str, ...], prefix: str) -> np.ndarray:
    """Unique SHA-256 ordering; no feature/coordinate-dependent selection."""
    if len(set(values)) != len(values):
        raise ValueError("Duplicate identity in hash-order universe")
    keys = [hashlib.sha256(f"{prefix}|{value}".encode("utf-8")).hexdigest() for value in values]
    if len(set(keys)) != len(keys):
        raise ValueError("Digest collision; no reseeding")
    return np.asarray(sorted(range(len(values)), key=keys.__getitem__), dtype=np.int64)


def gene_partition(gene_ids: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Frozen ID-only 80/20 split; both arrays address the same original gene order."""
    order = hash_order(gene_ids, "p08-natural-gene-split-v1")
    boundary = (4 * len(order)) // 5
    if min(boundary, len(order) - boundary) < 2:
        raise ValueError("Too few genes for the fixed split")
    return order[:boundary], order[boundary:]


def array_coordinates(rows_columns: np.ndarray) -> np.ndarray:
    """(array_row,array_col) -> (col/2,sqrt(3)*row/2), in array-pitch units."""
    values = np.asarray(rows_columns)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite node-by-two array indices")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Array indices must be integers")
    if len(np.unique((values[:, 0] + values[:, 1]) % 2)) != 1:
        raise ValueError("Inconsistent hexagonal array parity")
    return np.column_stack((values[:, 1] / 2.0, values[:, 0] * (np.sqrt(3.0) / 2.0)))


@dataclass(frozen=True)
class NaturalSliceMetadata:
    """Generator-only identities; row order is the original H5 barcode order."""

    sample_id: str
    h5_path: Path
    gene_ids: tuple[str, ...]
    barcodes: tuple[str, ...]
    positions: np.ndarray
    sources: dict[str, Any]


def read_metadata(
    root: Path,
    manifest_path: Path | None,
    packet_records: dict[str, Any],
    section_id: str,
    *,
    public_binding: dict[str, Any] | None = None,
) -> NaturalSliceMetadata:
    """Resolve manifest paths and read H5 identities/positions without loading counts.

    Unlike the historical Section-1-only reader, file paths need not be co-located.
    Original H5 and selected packet members must match saved source SHA-256 values.
    An explicit public_binding uses pinned provider identities and the same parser,
    without requiring a review packet or acquisition record.
    """
    if public_binding is None:
        if manifest_path is None:
            raise ValueError("Legacy reader requires a manifest path.")
        legacy_manifest: Path = resolve_project_path(root, manifest_path)
        manifest = json.loads(legacy_manifest.read_text(encoding="utf-8"))
        expression = [
            item
            for item in manifest["original_files"]
            if item["path"].endswith("_filtered_feature_bc_matrix.h5")
        ]
        if len(expression) != 1:
            raise ValueError("Manifest must identify one filtered H5")
        item = expression[0]
        h5_path = resolve_project_path(root, item["path"])
        h5_path.relative_to(root)
        if file_hash(h5_path) != item["sha256"]:
            raise ValueError("H5 source hash mismatch")
        positions_record = [
            row
            for row in packet_records["records"]
            if row["section_id"] == section_id and row["filename"] == "tissue_positions_list.csv"
        ]
        if len(positions_record) != 1:
            raise ValueError("Section-specific positions reference missing or ambiguous")
        position_entry = positions_record[0]
        if position_entry["sample_id"] != manifest["sample_id"]:
            raise ValueError("Section/sample source mismatch")
        if file_hash(legacy_manifest) != position_entry["source_manifest_sha256"]:
            raise ValueError("Source manifest differs from the reviewed packet")
        positions_path = resolve_project_path(root, position_entry["path"])
        positions_path.relative_to(root)
        if file_hash(positions_path) != position_entry["sha256"]:
            raise ValueError("Position source hash mismatch")
        provenance = {
            "manifest": legacy_manifest.relative_to(root).as_posix(),
            "manifest_sha256": file_hash(legacy_manifest),
            "h5": item["path"],
            "h5_sha256": item["sha256"],
            "positions": position_entry["path"],
            "positions_sha256": position_entry["sha256"],
        }
    else:
        manifest = {"sample_id": public_binding["sample_id"]}
        h5_path = resolve_project_path(root, public_binding["h5"])
        positions_path = resolve_project_path(root, public_binding["positions"])
        if file_hash(h5_path) != public_binding["h5_sha256"]:
            raise ValueError("Public H5 identity differs.")
        if file_hash(positions_path) != public_binding["positions_sha256"]:
            raise ValueError("Public position identity differs.")
        provenance = {
            **public_binding,
            "identity_role": "public provider input, not a review/acquisition record",
        }
    positions: dict[str, tuple[int, ...]] = {}
    with positions_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) != 6 or not row[0] or row[0] in positions:
                raise ValueError("Malformed/duplicate position record")
            numbers = tuple(int(value) for value in row[1:])
            if numbers[0] not in (0, 1):
                raise ValueError("Invalid in_tissue")
            positions[row[0]] = numbers
    h5py = importlib.import_module("h5py")
    with h5py.File(h5_path, "r") as handle:
        matrix = handle["matrix"]
        for key in ("shape", "barcodes", "features/id", "features/feature_type", "features/genome"):
            dataset = matrix[key]
            if not isinstance(matrix.get(key, getlink=True), h5py.HardLink):
                raise ValueError("Nonlocal HDF5 dataset")
            if dataset.is_virtual or dataset.external:
                raise ValueError("Nonlocal HDF5 storage")
        genes = tuple(value.decode("utf-8") for value in matrix["features/id"][:])
        barcodes = tuple(value.decode("utf-8") for value in matrix["barcodes"][:])
        if set(matrix["features/feature_type"][:]) != {b"Gene Expression"}:
            raise ValueError("Unexpected feature types")
        if set(matrix["features/genome"][:]) != {b"mm10"}:
            raise ValueError("Unexpected genome")
        if tuple(int(v) for v in matrix["shape"][:]) != (len(genes), len(barcodes)):
            raise ValueError("H5 identity/shape mismatch")
    if len(set(genes)) != len(genes) or not all(genes):
        raise ValueError("Gene IDs must remain unique; no symbol-based merging")
    if len(set(barcodes)) != len(barcodes) or any(value not in positions for value in barcodes):
        raise ValueError("Barcode duplicate or missing spatial record")
    aligned = np.asarray([positions[value] for value in barcodes], dtype=np.int64)
    return NaturalSliceMetadata(
        manifest["sample_id"],
        h5_path,
        genes,
        barcodes,
        aligned,
        provenance,
    )


def select_nodes(
    metadata: NaturalSliceMetadata, count: int = 300
) -> tuple[np.ndarray, dict[str, Any]]:
    """Choose by identity hash, then apply a separate section-specific anonymous order."""
    eligible = np.flatnonzero(metadata.positions[:, 0] == 1)
    if len(eligible) < count or count < 1:
        raise ValueError("Insufficient eligible nodes; do not replace the sample")
    identities = tuple(metadata.barcodes[i] for i in eligible)
    first = hash_order(identities, "p08-natural-pair-v1|" + metadata.sample_id)[:count]
    chosen = eligible[first]
    anonymous = hash_order(
        tuple(metadata.barcodes[i] for i in chosen), "p08-natural-order-v1|" + metadata.sample_id
    )
    selected = chosen[anonymous]
    return selected, {
        "sample_id": metadata.sample_id,
        "eligible_nodes": len(eligible),
        "anonymous_original_h5_rows": selected.tolist(),
        "anonymous_original_barcodes": [metadata.barcodes[i] for i in selected],
        "selection_rank_h5_rows": chosen.tolist(),
        "no_cross_section_identity_assumed": True,
    }


def read_selected_counts(metadata: NaturalSliceMetadata, indices: np.ndarray) -> csr_matrix:
    """Read only selected CSC columns into original-integer CSR nodes-by-genes."""
    h5py = importlib.import_module("h5py")
    data, genes, pointer = [], [], [0]
    with h5py.File(metadata.h5_path, "r") as handle:
        group = handle["matrix"]
        for key in ("data", "indices", "indptr"):
            dataset = group[key]
            if (
                not isinstance(group.get(key, getlink=True), h5py.HardLink)
                or dataset.is_virtual
                or dataset.external
            ):
                raise ValueError("Nonlocal sparse storage")
        indptr = group["indptr"][:]
        for index in indices:
            start, stop = int(indptr[index]), int(indptr[index + 1])
            values = group["data"][start:stop]
            columns = group["indices"][start:stop]
            if not np.issubdtype(values.dtype, np.integer) or np.any(values < 0):
                raise ValueError("Counts must be original nonnegative integers")
            data.append(values)
            genes.append(columns)
            pointer.append(pointer[-1] + len(values))
    result = csr_matrix(
        (np.concatenate(data), np.concatenate(genes), np.asarray(pointer)),
        shape=(len(indices), len(metadata.gene_ids)),
    )
    result.check_format(full_check=True)
    if not result.has_canonical_format:
        raise ValueError("Duplicate or unsorted count entries; no silent repair")
    return result


def prepare_feature_split(
    source: csr_matrix, target: csr_matrix, gene_ids: tuple[str, ...]
) -> dict[str, Any]:
    """Train-only normalization/HVG; independent heldout normalization, no evaluation."""
    if source.shape[1] != len(gene_ids) or target.shape[1] != len(gene_ids):
        raise ValueError("Counts must address the exact same gene ID order")
    train, heldout = gene_partition(gene_ids)
    xtrain, ytrain = log_expression(source[:, train]), log_expression(target[:, train])
    selected = source_gene_order(xtrain, tuple(gene_ids[i] for i in train))

    def heldout_features(counts: csr_matrix) -> np.ndarray:
        # A zero evaluation library is preserved, not dropped or pseudocount-filled.
        # Its cosine score is undefined if the later plan transports positive mass.
        counts = counts.astype(np.float64, copy=True)
        totals = np.asarray(counts.sum(1)).ravel()
        factors = np.zeros(len(totals), dtype=np.float64)
        np.divide(10000.0, totals, out=factors, where=totals > 0)
        counts.data *= np.repeat(factors, np.diff(counts.indptr))
        counts.data = np.log1p(counts.data)
        return counts.toarray()

    xh, yh = heldout_features(source[:, heldout]), heldout_features(target[:, heldout])
    return {
        "xf": xtrain[:, selected].toarray(),
        "yf": ytrain[:, selected].toarray(),
        "xh": xh,
        "yh": yh,
        "train_indices": train,
        "heldout_indices": heldout,
        "selected_indices": train[selected],
        "input_gene_ids": tuple(gene_ids[i] for i in train[selected]),
        "heldout_gene_ids": tuple(gene_ids[i] for i in heldout),
        "train_libraries_source": np.asarray(source[:, train].sum(1)).ravel(),
        "train_libraries_target": np.asarray(target[:, train].sum(1)).ravel(),
        "heldout_libraries_source": np.asarray(source[:, heldout].sum(1)).ravel(),
        "heldout_libraries_target": np.asarray(target[:, heldout].sum(1)).ravel(),
    }
