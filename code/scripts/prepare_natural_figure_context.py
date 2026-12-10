"""Prepare complete natural-tissue display arrays directly from pinned public HDF5 inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime
from public_input_provenance import checked_path, provider_files

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "code/src"))


def prepare_context(providers: Path, output_root: Path) -> Path:
    """Retain every native MOSTA bin and eligible DLPFC tissue spot, without fitting.

    HDF5 reads use the explicitly chosen interpreter with the inputs profile.
    RNA matrices are not loaded; the MOSTA descriptive texture is reconstructed
    exactly as ln(total_counts/n_genes_by_counts). Labels remain provider labels.
    """
    prepare_runtime(output_root)
    import h5py  # type: ignore[import-untyped]
    import numpy as np

    from paper2_alignment.dlpfc_inputs import read_labels, read_metadata
    from paper2_alignment.natural_pair_inputs import array_coordinates

    mosta = provider_files(PACKAGE, providers, "mosta")
    relative = "data/raw/dlpfc/pair_151669_151670/151670_preprocessed.h5"
    dlpfc = provider_files(PACKAGE, providers, "dlpfc", [relative])
    paths = {Path(row["path"]).name: checked_path(providers, row["path"]) for row in mosta}
    arrays: dict[str, Any] = {}
    records = []
    for side, name in zip(("source", "target"), ("E9.5_E1S1.MOSTA.h5ad", "E10.5_E1S1.MOSTA.h5ad")):
        with h5py.File(paths[name], "r") as data:
            xy = data["obsm/spatial"][:]
            names = data["obs/__categories/annotation"].asstr()[:]
            codes = data["obs/annotation"][:]
            if (codes < 0).any():
                raise ValueError("Published MOSTA labels contain missing category codes.")
            labels = np.asarray(names[codes], dtype=str)
            counts = data["obs/total_counts"][:].astype(float)
            genes = data["obs/n_genes_by_counts"][:].astype(float)
        if not (
            np.isfinite(xy).all()
            and np.isfinite(counts).all()
            and np.isfinite(genes).all()
            and (counts > 0).all()
            and (genes > 0).all()
        ):
            raise ValueError("Native MOSTA spatial or expression metadata is invalid.")
        prefix = "mosta_" + side + "_"
        arrays.update(
            {
                prefix + "xy": xy,
                prefix + "labels": labels,
                prefix + "total_counts": counts,
                prefix + "detected_genes": genes,
                prefix + "log_counts_per_gene": np.log(counts / genes),
                prefix + "window": xy[:, 0] <= np.median(xy[:, 0]),
            }
        )
        records.append(
            {
                "side": side,
                "observations": len(xy),
                "coordinate_sha256": hashlib.sha256(xy.tobytes()).hexdigest(),
                "classes": len(np.unique(labels)),
                "window": int(arrays[prefix + "window"].sum()),
            }
        )
    raw = checked_path(providers, relative)
    meta = read_metadata(raw, "151670")
    rows = np.flatnonzero(meta.eligible)
    labels = read_labels(raw, rows)
    order = ["Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM"]
    arrays["dlpfc_151670_xy"] = array_coordinates(meta.array_coordinates[rows])
    arrays["dlpfc_151670_layers"] = np.asarray(
        [order.index(label) for label in labels], dtype=np.int8
    )
    arrays["dlpfc_151670_h5_rows"] = rows
    run = new_artifact_directory(output_root, "quality", "natural_figure_context")
    np.savez_compressed(run / "native_context.npz", **arrays)
    binding = {
        "scope": "Public native metadata only; no prior plotted context or artwork",
        "provider_files": mosta + dlpfc,
        "mosta": records,
        "dlpfc_151670_eligible_spots": len(rows),
        "new_fits": 0,
        "rna_matrix_loaded": False,
        "physical_units_inferred": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "context_sha256": hashlib.sha256((run / "native_context.npz").read_bytes()).hexdigest(),
        "environment": {"python": sys.version, "numpy": np.__version__, "h5py": h5py.__version__},
    }
    source_files = [
        Path(__file__),
        PACKAGE / "code/scripts/public_input_provenance.py",
        PACKAGE / "code/src/paper2_alignment/dlpfc_inputs.py",
        PACKAGE / "code/src/paper2_alignment/natural_pair_inputs.py",
        PACKAGE / "code/configs/data_sources.json",
    ]
    binding["source_files_sha256"] = {
        path.relative_to(PACKAGE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }
    with zipfile.ZipFile(run / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            archive.write(path, path.relative_to(PACKAGE).as_posix())
    (run / "context_binding.json").write_text(
        json.dumps(binding, indent=2) + "\n", encoding="utf-8"
    )
    return run


def main() -> None:
    """Generate the raw-context resource with an explicit inputs-profile interpreter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "context": str(
                    prepare_context(args.provider_root.resolve(), args.output_root.resolve())
                )
            }
        )
    )


if __name__ == "__main__":
    main()
