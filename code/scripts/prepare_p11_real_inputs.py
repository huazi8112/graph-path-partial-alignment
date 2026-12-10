"""Extract nested 600-spot observations using frozen P08 identities and gene features."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable

from project_runtime import prepare_runtime, project_root, sha256
from public_input_provenance import checked_path

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402

from paper2_alignment import dlpfc_inputs, natural_pair_inputs  # noqa: E402
from paper2_alignment.p07_inputs import log_expression  # noqa: E402
from paper2_alignment.runtime_dependencies import require_runtime  # noqa: E402
from public_mouse_inputs import read_public_mouse_pair  # noqa: E402

DL = ROOT / "runs/research/p08_dlpfc_reference_001"
MO = ROOT / "runs/research/p08_natural_pair_inputs_001"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _nested_check(
    prediction: dict[str, Any],
    new_rows: list[np.ndarray],
    previous_rows: list[list[int]],
    previous: Path,
) -> None:
    with np.load(previous, allow_pickle=False) as old:
        np.testing.assert_array_equal(prediction["genes"], old["genes"])
        for prefix, rows, subset in zip(("x", "y"), new_rows, previous_rows, strict=True):
            lookup = {int(row): i for i, row in enumerate(rows)}
            indices = [lookup[row] for row in subset]
            for kind in ("f", "z"):
                np.testing.assert_array_equal(
                    prediction[prefix + kind][indices], old[prefix + kind]
                )


def _features(
    counts: list[Any], training: list[int], selected: Iterable[int]
) -> tuple[np.ndarray, np.ndarray]:
    positions = {index: i for i, index in enumerate(training)}
    selected_in_training = [positions[i] for i in selected]
    values = [log_expression(c[:, training])[:, selected_in_training].toarray() for c in counts]
    return values[0], values[1]


def prepare_dlpfc(
    input_root: Path | None = None, resource_root: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    """Return 600 observed roots per DLPFC slice using archived gene identities."""
    base = DL if input_root is None else input_root.resolve()
    resources = ROOT if resource_root is None else resource_root.resolve()
    config = _read(base / "effective_config.json")
    config["selection"]["nodes_per_section"] = 600
    old_ids = _read(base / "inputs/private/identity_map.json")
    split = _read(base / "inputs/private/gene_split.json")
    metadata, rows, counts = [], [], []
    for side in ("source", "target"):
        identity = old_ids[side]
        path = checked_path(resources, identity["path"])
        expected = next(r["sha256"] for r in config["source_files"] if r["name"] == path.name)
        if sha256(path) != expected:
            raise ValueError("DLPFC original hash mismatch.")
        meta = dlpfc_inputs.read_metadata(path, identity["sample_id"])
        selected = dlpfc_inputs.select_rows(meta, config)
        raw = dlpfc_inputs.selected_counts(meta, selected)
        metadata.append(meta)
        rows.append(selected)
        counts.append(dlpfc_inputs.align_columns(raw, meta.gene_ids, tuple(split["common_genes"])))
    xf, yf = _features(counts, split["training_indices"], split["selected_common_indices"])
    prediction = {
        "xf": xf,
        "yf": yf,
        "genes": np.asarray(split["input_genes"]),
        "xz": natural_pair_inputs.array_coordinates(metadata[0].array_coordinates[rows[0]]),
        "yz": natural_pair_inputs.array_coordinates(metadata[1].array_coordinates[rows[1]]),
        "a": np.full(600, 1 / 600),
        "b": np.full(600, 1 / 600),
        "m": np.asarray(0.75),
    }
    _nested_check(
        prediction,
        rows,
        [old_ids[s]["h5_rows"] for s in ("source", "target")],
        base / "inputs/public/prediction.npz",
    )
    identity_map = {
        side: {
            "sample_id": meta.sample_id,
            "h5_rows": row.tolist(),
            "spot_ids": [meta.spot_ids[i] for i in row],
        }
        for side, meta, row in zip(("source", "target"), metadata, rows, strict=True)
    }
    sources = [m.path for m in metadata] + [
        base / "effective_config.json",
        base / "inputs/private/identity_map.json",
        base / "inputs/private/gene_split.json",
        base / "inputs/public/prediction.npz",
    ]
    return prediction, identity_map, sources


def prepare_mouse(
    input_root: Path | None = None, resource_root: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    """Return 600 observed Mouse roots with original training-library denominators."""
    base = MO if input_root is None else input_root.resolve()
    resources = ROOT if resource_root is None else resource_root.resolve()
    old_ids = _read(base / "private/selected_nodes_before_counts.json")
    split = _read(base / "private/gene_split.json")
    metadata, rows, counts, identity_map = [], [], [], {}
    for side, meta in zip(
        ("section1", "section2"), read_public_mouse_pair(ROOT, resources), strict=True
    ):
        selected, identity = natural_pair_inputs.select_nodes(meta, 600)
        if meta.gene_ids != tuple(split["original_gene_ids"]):
            raise ValueError("Original Mouse gene ordering changed.")
        metadata.append(meta)
        rows.append(selected)
        counts.append(natural_pair_inputs.read_selected_counts(meta, selected))
        identity_map[side] = identity
    training, selected = (
        split["input_universe_original_columns"],
        split["selected_input_original_columns"],
    )
    xf, yf = _features(counts, training, selected)
    prediction = {
        "xf": xf,
        "yf": yf,
        "genes": np.asarray([split["original_gene_ids"][i] for i in selected]),
        "xz": natural_pair_inputs.array_coordinates(metadata[0].positions[rows[0], 1:3]),
        "yz": natural_pair_inputs.array_coordinates(metadata[1].positions[rows[1], 1:3]),
        "a": np.full(600, 1 / 600),
        "b": np.full(600, 1 / 600),
        "m": np.asarray(0.75),
    }
    _nested_check(
        prediction,
        rows,
        [old_ids[s]["anonymous_original_h5_rows"] for s in ("section1", "section2")],
        base / "public/prediction.npz",
    )
    sources = [
        ROOT / "code/configs/data_sources.json",
        base / "effective_config.json",
        base / "private/gene_split.json",
        base / "private/selected_nodes_before_counts.json",
        base / "public/prediction.npz",
    ]
    for meta in metadata:
        sources.extend(checked_path(resources, meta.sources[k]) for k in ("h5", "positions"))
    return prediction, identity_map, sources


def main() -> int:
    """Freeze extraction rules before reading new rows; never overwrite prior preparations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run")
    parser.add_argument("--check-runtime", action="store_true")
    parser.add_argument("--recover-failed", action="store_true")
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    parser.add_argument("--dlpfc-inputs", type=Path, default=DL)
    parser.add_argument("--mouse-inputs", type=Path, default=MO)
    args = parser.parse_args()
    runtime = require_runtime("inputs")
    if args.check_runtime:
        print(json.dumps({"runtime": "PASS", "dependencies": runtime}, sort_keys=True))
        return 0
    if args.run is None:
        parser.error("--run is required unless --check-runtime is used")
    run = (ROOT / args.run).resolve()
    if not run.is_dir():
        raise ValueError("Expected an existing explicitly selected new experiment directory.")
    out = run / "inputs_600"
    prefix = ""
    if args.recover_failed:
        if _read(out / "status.json")["status"] != "FAIL":
            raise ValueError("Recovery requires a retained failed preparation.")
        if any((out / name).exists() for name in ("dlpfc", "mouse")):
            raise ValueError("Recovery must not replace existing public data.")
        prefix = "recovery_001_"
    else:
        out.mkdir(exist_ok=False)

    def record(name: str) -> Path:
        return out / (prefix + name)

    logger = logging.getLogger("p11_input_preparation")
    handler = logging.FileHandler(record("preparation.log"), mode="x", encoding="utf-8")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    success = False
    try:
        _write(
            record("frozen_extraction.json"),
            {
                "count_per_slice": 600,
                "old_300_must_be_exact_nested_subset": True,
                "selection": (
                    "Existing P08 ID-hash prefixes, first 600 eligible IDs, "
                    "original anonymous order"
                ),
                "features": "Exact previous 2000 genes, no variance selection refit",
                "normalization": (
                    "log1p(10000*counts/library), existing full training-gene universe"
                ),
                "labels_used_in_selection": False,
                "mass_is_oracle": False,
                "supplied_analysis_mass": 0.75,
            },
        )
        logger.info("Using the explicitly selected interpreter and checked dependency versions.")
        _write(
            record("environment.json"),
            {
                "python": platform.python_version(),
                "dependencies": runtime,
            },
        )
        dl, dl_ids, dl_sources = prepare_dlpfc(args.dlpfc_inputs, args.resource_root)
        mo, mo_ids, mo_sources = prepare_mouse(args.mouse_inputs, args.resource_root)
        for name, prediction, identity in (("dlpfc", dl, dl_ids), ("mouse", mo, mo_ids)):
            if prediction["xf"].shape != (600, 2000) or prediction["yf"].shape != (600, 2000):
                raise ValueError("Unexpected prepared feature dimensions.")
            dataset = out / name
            dataset.mkdir(exist_ok=False)
            np.savez_compressed(dataset / "prediction.npz", **prediction)
            _write(dataset / "identities.json", identity)
        source_files = sorted(set(dl_sources + mo_sources))
        roots = {
            "package": ROOT.resolve(),
            "dlpfc_inputs": args.dlpfc_inputs.resolve(),
            "mouse_inputs": args.mouse_inputs.resolve(),
            "resources": args.resource_root.resolve(),
        }

        def source_id(path: Path) -> str:
            for role, source_root in roots.items():
                if path.resolve().is_relative_to(source_root):
                    return role + "/" + path.resolve().relative_to(source_root).as_posix()
            raise ValueError("Prepared source lies outside the explicit input roots.")

        _write(record("source_hashes.json"), {source_id(p): sha256(p) for p in source_files})
        # No labels are read: this extension checks computational resources only.
        _write(
            record("public_hashes.json"),
            {
                f"{name}/prediction.npz": sha256(out / name / "prediction.npz")
                for name in ("dlpfc", "mouse")
            },
        )
        sources = [
            Path(__file__),
            ROOT / "code/scripts/project_runtime.py",
            ROOT / "code/src/paper2_alignment/dlpfc_inputs.py",
            ROOT / "code/src/paper2_alignment/natural_pair_inputs.py",
            ROOT / "code/src/paper2_alignment/p07_inputs.py",
            ROOT / "code/src/paper2_alignment/run_paths.py",
            ROOT / "code/src/paper2_alignment/runtime_dependencies.py",
            ROOT / "code/scripts/public_mouse_inputs.py",
            ROOT / "code/scripts/public_input_provenance.py",
        ]
        with zipfile.ZipFile(record("source_snapshot.zip"), "x", zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, path.relative_to(ROOT).as_posix())
        success = True
        logger.info("Prepared both 600-spot inputs; original 300 rows match exactly.")
    except Exception:
        logger.exception("Input preparation failed. Partial artifacts retained.")
        raise
    finally:
        _write(
            record("status.json"),
            {"status": "PASS" if success else "FAIL", "transport_solves": 0},
        )
        handler.close()
        logger.removeHandler(handler)
        _write(
            record("sha256_manifest.json"),
            {
                p.relative_to(out).as_posix(): sha256(p)
                for p in sorted(out.rglob("*"))
                if p.is_file()
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
