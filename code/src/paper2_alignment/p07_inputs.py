"""Generator-only sparse Visium reader and protocol preparation, with private identity maps."""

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
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from .p07_contracts import FloatArray, PredictionPair, PredictionView, immutable
from .p07_evaluation import EvaluationMap


def file_hash(path: Path) -> str:
    """Bounded-memory SHA-256; input files are opened read-only."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@dataclass(frozen=True)
class RawSlice:
    """Private raw counts: CSR spots by gene IDs; xy in full-resolution pixels."""

    counts: Any
    gene_ids: tuple[str, ...]
    gene_symbols: tuple[str, ...]
    barcodes: tuple[str, ...]
    coordinates: FloatArray
    array_columns: np.ndarray
    in_tissue: np.ndarray
    sample_id: str
    scales: dict[str, float]

    def validate(self) -> None:
        """Do not silently join, merge, renormalize or discard invalid raw records."""
        n, g = self.counts.shape
        if n < 1 or g < 2:
            raise ValueError("Raw slice requires spots and at least two original genes.")
        if not isinstance(self.counts, csr_matrix) or len(self.barcodes) != n:
            raise ValueError("Raw counts must be CSR spots by genes.")
        if len(self.gene_ids) != g or len(self.gene_symbols) != g:
            raise ValueError("Feature identity dimensions differ.")
        if (
            len(set(self.gene_ids)) != g
            or len(set(self.barcodes)) != n
            or not all(self.gene_ids)
            or not all(self.barcodes)
        ):
            raise ValueError("Duplicate/empty gene IDs or original barcodes.")
        if self.coordinates.shape != (n, 2) or self.array_columns.shape != (n,):
            raise ValueError("Raw spatial dimensions differ.")
        if self.in_tissue.shape != (n,) or not np.isin(self.in_tissue, [0, 1]).all():
            raise ValueError("Invalid tissue flags.")
        if not np.isfinite(self.coordinates).all() or len(np.unique(self.coordinates, axis=0)) != n:
            raise ValueError("Nonfinite/duplicate pixel coordinates.")
        if (
            not np.issubdtype(self.counts.dtype, np.integer)
            or np.any(self.counts.data < 0)
            or not self.counts.has_canonical_format
        ):
            raise ValueError("Counts require canonical sparse nonnegative integers.")


def read_raw_slice(directory: Path, *, manifest: dict[str, Any] | None = None) -> RawSlice:
    """Verify the local manifest and load H5/coordinate metadata, without image access.

    Returns private original identities and unnormalized integer CSR counts.
    An explicit manifest binds public provider files without reading acquisition
    records; omitting it preserves the legacy local-manifest API. Gene/barcode
    order and full-resolution pixel coordinates are unchanged.
    Raises ImportError when the selected existing environment lacks h5py.
    """
    directory = directory.resolve()
    if manifest is None:
        manifest = json.loads((directory / "source_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["original_files"] + manifest["extracted_spatial_metadata"]:
        relative = Path(item["path"])
        # Manifests use project-relative paths; resolve their original basename within this set.
        local = directory / ("spatial" if "member" in item else "") / relative.name
        if not local.resolve().is_relative_to(directory) or file_hash(local) != item["sha256"]:
            raise ValueError("Raw file manifest binding failed.")
    positions: dict[str, tuple[int, ...]] = {}
    with (directory / "spatial/tissue_positions_list.csv").open(encoding="utf-8") as stream:
        for values in csv.reader(stream):
            if len(values) != 6 or not values[0] or values[0] in positions:
                raise ValueError("Invalid six-column positions or duplicate barcode.")
            numbers = tuple(int(x) for x in values[1:])
            if numbers[0] not in (0, 1):
                raise ValueError("Invalid in_tissue flag.")
            positions[values[0]] = numbers
    h5py = importlib.import_module("h5py")
    expression = directory / Path(manifest["original_files"][0]["path"]).name
    with h5py.File(expression, "r") as handle:
        for name in ["matrix", "matrix/features"]:
            if not isinstance(handle.get(name, getlink=True), h5py.HardLink):
                raise ValueError("Non-local HDF5 link.")
        group = handle["matrix"]
        for name in [
            "data",
            "indices",
            "indptr",
            "shape",
            "barcodes",
            "features/id",
            "features/name",
            "features/feature_type",
            "features/genome",
        ]:
            if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                raise ValueError("Missing or non-local HDF5 dataset.")
            if group[name].is_virtual or group[name].external:
                raise ValueError("Virtual/external HDF5 storage is forbidden.")

        def decode(name: str) -> tuple[str, ...]:
            return tuple(x.decode("utf-8") for x in group[name][:])

        genes, symbols, barcodes = (
            decode("features/id"),
            decode("features/name"),
            decode("barcodes"),
        )
        if set(decode("features/feature_type")) != {"Gene Expression"}:
            raise ValueError("Unexpected feature universe; do not silently filter.")
        if set(decode("features/genome")) != {"mm10"}:
            raise ValueError("Unexpected reference genome.")
        from scipy.sparse import csc_matrix

        original = csc_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=tuple(int(x) for x in group["shape"][:]),
        )
        original.check_format(full_check=True)
        counts = original.T.tocsr(copy=True)
    if any(x not in positions for x in barcodes):
        raise ValueError("Expression barcode has no coordinate record.")
    aligned = np.asarray([positions[x] for x in barcodes], dtype=np.int64)
    scales = json.loads((directory / "spatial/scalefactors_json.json").read_text(encoding="utf-8"))
    for key in [
        "spot_diameter_fullres",
        "fiducial_diameter_fullres",
        "tissue_hires_scalef",
        "tissue_lowres_scalef",
    ]:
        if (
            not isinstance(scales[key], (int, float))
            or isinstance(scales[key], bool)
            or not np.isfinite(scales[key])
            or scales[key] <= 0
        ):
            raise ValueError("Invalid scale metadata.")
    raw = RawSlice(
        counts,
        genes,
        symbols,
        barcodes,
        immutable(aligned[:, [4, 3]].astype(float)),
        immutable(aligned[:, 2]),
        immutable(aligned[:, 0]),
        manifest["sample_id"],
        scales,
    )
    raw.validate()
    for buffer in (counts.data, counts.indices, counts.indptr):
        buffer.flags.writeable = False
    return raw


def anonymous_order(barcodes: tuple[str, ...], sample_id: str, side: str) -> np.ndarray:
    """Generator-only ordering; resulting hashes and barcodes never enter the predictor."""
    keys = [
        hashlib.sha256(f"p07-order-v1|{side}|{sample_id}|{x}".encode()).hexdigest()
        for x in barcodes
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("Nonunique ordering digest; refuse ambiguous anonymous ordering.")
    return np.asarray(sorted(range(len(keys)), key=keys.__getitem__), dtype=np.int64)


def log_expression(counts: Any) -> Any:
    """Sparse log1p(10000 * count / total over the entire original gene universe)."""
    totals = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
    if np.any(totals <= 0):
        raise ValueError("Zero-UMI row cannot be normalized.")
    result = counts.astype(np.float64, copy=True)
    result.data *= np.repeat(10000.0 / totals, np.diff(result.indptr))
    result.data = np.log1p(result.data)
    return result


def source_gene_order(features: Any, gene_ids: tuple[str, ...]) -> np.ndarray:
    """Population variance on source only; at most 2000 genes, ID lexicographic ties."""
    columns = features.tocsc()
    n, g = columns.shape
    variances = np.zeros(g, dtype=np.float64)
    for j in range(g):
        values = columns.data[columns.indptr[j] : columns.indptr[j + 1]]
        if not len(values) or (len(values) == n and np.ptp(values) == 0):
            continue
        mean = values.sum() / n
        variances[j] = (np.sum((values - mean) ** 2) + (n - len(values)) * mean**2) / n
    selected = [i for i in range(g) if variances[i] > 0]
    selected.sort(key=lambda i: (-variances[i], gene_ids[i]))
    if len(selected) < 2:
        raise ValueError("Fewer than two nonconstant source genes.")
    return np.asarray(selected[:2000], dtype=np.int64)


def make_fixture_pair(
    raw: RawSlice, *, complete: bool = False
) -> tuple[PredictionPair, EvaluationMap]:
    """Apply the frozen generator to an in-memory fixture; real smoke never calls it.

    The function is reusable after future execution approval; this engineering
    entry only calls it on small fixtures, not on the real mouse mother slice.
    """
    raw.validate()
    totals = np.asarray(raw.counts.sum(axis=1)).ravel()
    eligible = np.flatnonzero((raw.in_tissue == 1) & (totals > 0))
    columns = raw.array_columns[eligible]
    span = int(columns.max() - columns.min())
    if span <= 0:
        raise ValueError("Zero array_col span.")
    relative = columns - columns.min()
    source = eligible[4 * relative <= 3 * span]
    target = source.copy() if complete else eligible[4 * relative >= span]
    if min(len(source), len(target)) < 13:
        raise ValueError("Each frozen k=12 view requires at least 13 nodes.")

    def reorder(rows: np.ndarray, side: str) -> np.ndarray:
        ids = tuple(raw.barcodes[i] for i in rows)
        return rows[anonymous_order(ids, raw.sample_id, side)]

    source, target = reorder(source, "source"), reorder(target, "target")
    common = set(source) & set(target)
    if not common or (not complete and (len(common) == len(source) or len(common) == len(target))):
        raise ValueError("Support endpoint labels are degenerate.")
    source_all = log_expression(raw.counts[source])
    selected = source_gene_order(source_all, raw.gene_ids)
    xf = np.asarray(source_all[:, selected].toarray(), dtype=np.float64)
    yf = np.asarray(log_expression(raw.counts[target])[:, selected].toarray(), dtype=np.float64)
    xy = raw.coordinates[source]
    spacing = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Source nearest-neighbor spacing is not positive.")
    transformed = raw.coordinates[target] @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    transformed += spacing * np.array([10.0, -7.0])
    w = 1.0 / max(len(source), len(target))

    def view(features: FloatArray, coords: FloatArray) -> PredictionView:
        n = len(features)
        return PredictionView(
            immutable(features),
            immutable(coords / spacing),
            immutable(np.full(n, w)),
            immutable(np.arange(n, dtype=np.int64)),
        )

    pair = PredictionPair(
        view(xf, xy),
        view(yf, transformed),
        tuple(raw.gene_ids[i] for i in selected),
        len(common) * w,
        spacing,
    )
    pair.validate()
    private = EvaluationMap(
        tuple(raw.barcodes[i] for i in source),
        tuple(raw.barcodes[i] for i in target),
        immutable(raw.coordinates[source]),
        immutable(raw.coordinates[target]),
        tuple(int(i) for i in source),
        tuple(int(i) for i in target),
    )
    return pair, private
