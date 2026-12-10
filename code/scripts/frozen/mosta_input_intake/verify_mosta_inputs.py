"""Read only coordinates, row identifiers and published annotation from the source files."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from public_input_provenance import provider_files  # noqa: E402

ROOT = _FROZEN.output_root
RUN = _FROZEN.run_directory()
DEST = ROOT / "data/raw/mosta/embryo_e9_5_e10_5"

from paper2_alignment.runtime_dependencies import require_runtime  # noqa: E402

_RUNTIME = require_runtime("inputs")
import h5py  # type: ignore[import-untyped]  # noqa: E402


def decode_category(codes: np.ndarray, categories: np.ndarray) -> np.ndarray:
    """Decode one AnnData categorical column with -1 as the missing-row sentinel."""
    if codes.ndim != 1 or codes.dtype.kind not in "iu" or np.any(codes < -1):
        raise ValueError("Invalid AnnData category codes.")
    valid = codes >= 0
    if categories.ndim != 1 or np.any(codes[valid] >= len(categories)):
        raise ValueError("Invalid AnnData categories or out-of-range codes.")
    labels = np.full(len(codes), "", dtype=object)
    labels[valid] = categories[codes[valid]]
    return np.asarray(labels, dtype=str)


def read_strings(node: Any) -> np.ndarray:
    """Read an AnnData string column in array, modern categorical or legacy form."""
    if isinstance(node, h5py.Group):
        if not {"codes", "categories"}.issubset(node):
            raise ValueError(f"Unsupported string-column encoding: {node.name}")
        return decode_category(node["codes"][...], read_strings(node["categories"]))
    if h5py.check_string_dtype(node.dtype):
        return np.asarray(node.asstr()[...], dtype=str)
    category_name = "__categories/" + node.name.rsplit("/", 1)[-1]
    if category_name in node.parent and node.dtype.kind in "iu":
        return decode_category(node[...], read_strings(node.parent[category_name]))
    raise ValueError(f"Expected a string dataset: {node.name}")


def ordered_id_sha(ids: np.ndarray) -> str:
    """Hash source-order observation IDs with length prefixes."""
    digest = hashlib.sha256()
    for row in ids:
        encoded = row.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def inspect_file(source: dict[str, Any]) -> dict[str, Any]:
    """Inspect HDF5 schema without loading the expression array."""
    path = ROOT / source["path"]
    if _frozen_input(path).stat().st_size != source["bytes"] or source["status"] != "passed":
        raise ValueError(f"Invalid verified public container for {path.name}.")
    with h5py.File(_frozen_input(path), "r") as h5:
        obs = h5["obs"]
        idx = obs.attrs.get("_index", "_index")
        if isinstance(idx, bytes):
            idx = idx.decode("utf-8")
        ids = read_strings(obs[idx])
        coord = h5["obsm/spatial"]
        xy = coord[...]
        if ids.ndim != 1 or len(ids) == 0 or np.any(ids == ""):
            raise ValueError("Expected a nonempty one-dimensional observation index.")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("Duplicate observation identifiers within a section.")
        if xy.shape != (len(ids), 2) or xy.dtype.kind not in "fiu" or not np.isfinite(xy).all():
            raise ValueError("Coordinates are not a finite observation-by-two numeric matrix.")
        observed = {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in coord.attrs.items()
            if isinstance(value, (str, int, float, np.ndarray))
        }
        record = {
            "observation_count": len(ids),
            "obs_index_key": f"obs/{idx}",
            "ordered_observation_id_sha256": ordered_id_sha(ids),
            "observation_columns": sorted(obs.keys()),
            "coordinates_key": "obsm/spatial",
            "coordinate_dtype": str(xy.dtype),
            "coordinate_shape": list(xy.shape),
            "coordinate_min_xy": xy.min(axis=0).tolist(),
            "coordinate_max_xy": xy.max(axis=0).tolist(),
            "coordinate_nonunique_rows": len(ids) - len(np.unique(xy, axis=0)),
            "coordinate_metadata": observed,
            "coordinate_array_sha256": hashlib.sha256(xy.tobytes(order="C")).hexdigest(),
            "unstructured_metadata_keys": sorted(h5["uns"].keys()) if "uns" in h5 else [],
        }
        label_status = "missing"
        if "annotation" in obs:
            labels = read_strings(obs["annotation"])
            if labels.shape != ids.shape:
                raise ValueError("The published label field does not share the observation axis.")
            unknown = {"", "nan", "<na>"}
            valid = [label for label in labels if label.strip().lower() not in unknown]
            counts = Counter(valid)
            label_status = "passed" if len(counts) > 1 else "limited"
            record.update(
                {
                    "annotation_key": "obs/annotation",
                    "annotation_count": len(valid),
                    "annotation_missing_count": len(ids) - len(valid),
                    "annotation_class_count": len(counts),
                    "annotation_categories": dict(sorted(counts.items())),
                }
            )
        for identity in ["slice", "slice_id", "sample", "sample_id", "stage", "timepoint"]:
            if identity in obs:
                try:
                    values = read_strings(obs[identity])
                except ValueError:
                    continue
                unique = sorted(set(values.tolist()))
                if len(unique) <= 20:
                    record.setdefault("sample_metadata", {})[identity] = unique
    return {
        **source,
        **record,
        "coordinate_status": "passed",
        "published_annotation_status": label_status,
    }


def write_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main() -> None:
    """Check both source rows and write the bound data manifest."""
    # Identity verification of supplied local bytes is not a download receipt.
    verified = provider_files(_FROZEN.package, _FROZEN.resource_root, "mosta")
    receipt = [
        {**row, "file_name": Path(row["path"]).name, "status": "passed"}
        for row in sorted(verified, key=lambda row: row["path"], reverse=True)
    ]
    rows: list[dict[str, Any]] = []
    for source in receipt:
        try:
            rows.append(inspect_file(source))
        except (KeyError, OSError, ValueError) as error:
            rows.append({**source, "coordinate_status": "failed", "error": str(error)})
    manifest = {
        "dataset": "MOSTA Stereo-seq mouse embryo",
        "accession": "STDS0000058",
        "input_identity_manifest": "code/configs/data_sources.json",
        "record_kind": "Offline verification of exact provider containers; no acquisition claim",
        "publisher_catalog": "https://db.cngb.org/stomics/mosta/download/",
        "environment": {
            "python": platform.python_version(),
            "h5py": h5py.__version__,
            "hdf5": h5py.version.hdf5_version,
            "numpy": np.__version__,
        },
        "files": rows,
    }
    write_json(RUN / "input_verification.json", manifest)
    if len(rows) != 2 or any(r["coordinate_status"] != "passed" for r in rows):
        sys.exit(1)
    DEST.mkdir(parents=True, exist_ok=True)
    write_json(DEST / "source_manifest.json", manifest)
    for row in rows:
        print(
            row["file_name"],
            row["observation_count"],
            row.get("annotation_class_count"),
            row.get("annotation_missing_count"),
            row["published_annotation_status"],
        )


if __name__ == "__main__":
    main()
