"""Local NPZ and Matrix Market input contracts for spatial LAC alignment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread  # type: ignore[import-untyped]
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.lac_alignment import SpatialSlice, _validated


def local_path(path: Path, root: Path) -> Path:
    """Resolve an existing file within the explicitly selected project."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError("Input must be an existing file inside the selected project.")
    return resolved


def load_slice(path: Path, root: Path) -> tuple[SpatialSlice, list[Path]]:
    """Read a slice and return all accessed files for provenance hashing.

    NPZ stores coordinates, gene_ids, spot_ids and expression, or CSR data,
    indices, indptr, shape. Pickled objects are forbidden. JSON describes a
    Matrix Market input with matrix, genes, barcodes, positions and orientation.
    ID files use their first TSV column. Positions CSV must contain spot_id,x,y.
    Coordinates are joined to the exact barcode order without dropping rows.
    All JSON paths are relative to that JSON and remain within root.
    """
    path = local_path(path, root)
    files = [path]
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            expression = (
                arrays["expression"]
                if "expression" in arrays
                else csr_matrix(
                    (arrays["data"], arrays["indices"], arrays["indptr"]),
                    shape=tuple(arrays["shape"]),
                )
            )
            if any(
                arrays[k].dtype.kind != "U" or arrays[k].ndim != 1 for k in ("gene_ids", "spot_ids")
            ):
                raise ValueError("NPZ identifiers require one-dimensional Unicode string arrays.")
            result = SpatialSlice(
                expression,
                arrays["coordinates"],
                tuple(arrays["gene_ids"].tolist()),
                tuple(arrays["spot_ids"].tolist()),
            )
    elif path.suffix == ".json":
        spec = json.loads(path.read_text(encoding="utf-8"))
        if set(spec) != {"matrix", "genes", "barcodes", "positions", "orientation"}:
            raise ValueError("Matrix Market specification has missing or unknown fields.")
        inputs = {
            k: local_path(path.parent / spec[k], root)
            for k in ("matrix", "genes", "barcodes", "positions")
        }
        files.extend(inputs.values())
        ids = {}
        for k in ("genes", "barcodes"):
            with inputs[k].open(encoding="utf-8", newline="") as stream:
                ids[k] = tuple(row[0] for row in csv.reader(stream, delimiter="\t"))
        with inputs["positions"].open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        lookup = {r["spot_id"]: [float(r["x"]), float(r["y"])] for r in rows}
        if len(lookup) != len(rows) or set(lookup) != set(ids["barcodes"]):
            raise ValueError("Position identities must uniquely equal the matrix barcodes.")
        matrix = mmread(inputs["matrix"])
        if spec["orientation"] not in ("genes_by_spots", "spots_by_genes"):
            raise ValueError("Declare the Matrix Market orientation explicitly.")
        if spec["orientation"] == "genes_by_spots":
            matrix = matrix.T
        # COO duplicates must be rejected before CSR conversion would sum them.
        if hasattr(matrix, "row"):
            keys = np.column_stack((matrix.row, matrix.col))
            if len(np.unique(keys, axis=0)) != len(keys):
                raise ValueError("Duplicate Matrix Market entries require upstream resolution.")
        result = SpatialSlice(
            csr_matrix(matrix),
            np.asarray([lookup[s] for s in ids["barcodes"]]),
            ids["genes"],
            ids["barcodes"],
        )
    else:
        raise ValueError("Use the NPZ or Matrix Market JSON contract documented for LAC-OT.")
    _validated(result)
    return result, files
