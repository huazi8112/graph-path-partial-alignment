"""Generator-only adaptation of published AnnData CSR inputs; no solver imports."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from .natural_pair_inputs import array_coordinates, hash_order
from .p07_inputs import log_expression, source_gene_order


@dataclass(frozen=True)
class DlpfcMetadata:
    """Original H5 row/column identities; never passed to a prediction worker."""

    sample_id: str
    path: Path
    spot_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    array_coordinates: np.ndarray
    eligible: np.ndarray


def read_metadata(path: Path, sample_id: str) -> DlpfcMetadata:
    """Read only identity/QC/array fields, without reading anatomical labels."""
    h5py = importlib.import_module("h5py")
    with h5py.File(path, "r") as handle:
        spots = tuple(handle["obs/_index"].asstr()[:])
        genes = tuple(handle["var/gene_ids"].asstr()[:])
        shape = tuple(int(x) for x in handle["X"].attrs["shape"])
        tissue = np.asarray(handle["obs/in_tissue"][:])
        discard = np.asarray(handle["obs/discard"][:])
        coordinates = np.column_stack((handle["obs/array_row"][:], handle["obs/array_col"][:]))
    if shape != (len(spots), len(genes)) or not all(spots) or not all(genes):
        raise ValueError("AnnData identity dimensions differ")
    if len(set(spots)) != len(spots) or len(set(genes)) != len(genes):
        raise ValueError("Duplicate original identities")
    if tissue.shape != (len(spots),) or discard.shape != tissue.shape:
        raise ValueError("Invalid QC field dimensions")
    if not np.isin(tissue, [0, 1]).all() or not np.isin(discard, [False, True]).all():
        raise ValueError("Missing or invalid QC fields")
    array_coordinates(coordinates)
    return DlpfcMetadata(sample_id, path, spots, genes, coordinates, (tissue == 1) & (discard == 0))


def select_rows(metadata: DlpfcMetadata, config: dict[str, Any]) -> np.ndarray:
    """Return exactly the frozen ID-hash sample in its separate anonymous order."""
    rule = config["selection"]
    eligible = np.flatnonzero(metadata.eligible)
    count = int(rule["nodes_per_section"])
    if len(eligible) < count:
        raise ValueError("Insufficient eligible spots; no automatic smaller sample")
    ids = tuple(metadata.spot_ids[i] for i in eligible)
    prefix = f"{rule['selection_prefix']}|{metadata.sample_id}"
    selected = eligible[hash_order(ids, prefix)[:count]]
    selected_ids = tuple(metadata.spot_ids[i] for i in selected)
    anonymous = f"{rule['anonymous_order_prefix']}|{metadata.sample_id}"
    return selected[hash_order(selected_ids, anonymous)]


def common_genes(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
    """Join unique gene IDs without symbols, missing-gene filling or reordering inputs."""
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("Duplicate gene IDs; cannot join")
    result = tuple(sorted(set(left) & set(right)))
    if len(result) < 3:
        raise ValueError("Insufficient shared gene IDs")
    return result


def selected_counts(metadata: DlpfcMetadata, rows: np.ndarray) -> Any:
    """Read selected CSR rows only; sort a copy, rejecting duplicate gene entries."""
    h5py = importlib.import_module("h5py")
    pieces, columns, pointer = [], [], [0]
    with h5py.File(metadata.path, "r") as handle:
        group = handle["X"]
        if group.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError("Expected published CSR matrix")
        indptr = group["indptr"][:]
        for row in rows:
            start, end = int(indptr[row]), int(indptr[row + 1])
            indices = group["indices"][start:end]
            values = group["data"][start:end]
            if len(np.unique(indices)) != len(indices):
                raise ValueError("Duplicate sparse entries; no silent summation")
            columns.extend(indices.tolist())
            pieces.extend(values.tolist())
            pointer.append(len(pieces))
    result = csr_matrix(
        (np.asarray(pieces, dtype=np.float64), np.asarray(columns), np.asarray(pointer)),
        shape=(len(rows), len(metadata.gene_ids)),
    )
    result.check_format(full_check=True)
    if not np.isfinite(result.data).all() or np.any(result.data < 0):
        raise ValueError("Invalid expression values")
    if not np.equal(result.data, np.floor(result.data)).all():
        raise ValueError("Input is not the accepted integer-valued counts representation")
    result.sort_indices()
    return result


def align_columns(counts: Any, original: tuple[str, ...], joined: tuple[str, ...]) -> Any:
    """Address the same shared ID order in each original sparse matrix."""
    lookup = {gene: i for i, gene in enumerate(original)}
    if len(lookup) != len(original) or not set(joined).issubset(lookup):
        raise ValueError("Ambiguous or unavailable shared genes")
    aligned = counts[:, [lookup[gene] for gene in joined]].copy()
    aligned.sort_indices()
    return aligned


def split_features(
    source: Any, target: Any, genes: tuple[str, ...], config: dict[str, Any]
) -> dict[str, Any]:
    """Fit source-only feature variance on the ID-frozen training gene partition."""
    rule = config["genes"]
    order = hash_order(genes, rule["split_prefix"])
    boundary = 4 * len(genes) // 5
    training, heldout = order[:boundary], order[boundary:]
    left = log_expression(source[:, training])
    right = log_expression(target[:, training])
    selected = source_gene_order(left, tuple(genes[i] for i in training))
    selected = selected[: int(rule["maximum_input_genes"])]

    def evaluation_features(counts: Any) -> np.ndarray:
        dense = counts[:, heldout].toarray().astype(np.float64)
        totals = dense.sum(axis=1)
        factors = np.zeros(len(totals), dtype=np.float64)
        np.divide(10000.0, totals, out=factors, where=totals > 0)
        return np.log1p(dense * factors[:, None])

    return {
        "xf": left[:, selected].toarray(),
        "yf": right[:, selected].toarray(),
        "xh": evaluation_features(source),
        "yh": evaluation_features(target),
        "training": training,
        "heldout": heldout,
        "selected": training[selected],
        "training_genes": tuple(genes[i] for i in training),
        "heldout_genes": tuple(genes[i] for i in heldout),
        "input_genes": tuple(genes[i] for i in training[selected]),
    }


def read_labels(path: Path, rows: np.ndarray) -> tuple[str, ...]:
    """Evaluator export only, called after public input is sealed; no label fitting."""
    h5py = importlib.import_module("h5py")
    with h5py.File(path, "r") as handle:
        dataset = handle["obs/layer_guess_reordered"]
        categories = handle[dataset.attrs["categories"]].asstr()[:]
        codes = dataset[:]
        return tuple(str(categories[codes[row]]) if codes[row] >= 0 else "" for row in rows)
