"""Prepare and independently audit the frozen DLPFC input; never solve OT/GW."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import logging
import shutil
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, project_root, sha256
from public_input_provenance import (
    checked_path,
    provider_files,
    verify_source_contract,
    write_public_protocol,
)

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from scipy.sparse import load_npz, save_npz  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.dlpfc_inputs import (  # noqa: E402
    align_columns,
    common_genes,
    read_labels,
    read_metadata,
    select_rows,
    selected_counts,
    split_features,
)
from paper2_alignment.natural_pair_inputs import array_coordinates  # noqa: E402


def save(path: Path, value: Any) -> None:
    """Write fresh JSON evidence with no silent overwrite or nonfinite constants."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def independent_audit(
    output: Path, config: dict[str, Any], resource_root: Path | None = None
) -> dict[str, Any]:
    """AnnData/dense reconstruction, independent ID sorting and variance ranking."""
    resources = ROOT if resource_root is None else resource_root.resolve()
    anndata = importlib.import_module("anndata")
    mapping = json.loads((output / "inputs/private/identity_map.json").read_text("utf-8"))
    split = json.loads((output / "inputs/private/gene_split.json").read_text("utf-8"))
    genes = split["common_genes"]
    training, heldout = split["training_indices"], split["heldout_indices"]
    selected_ids = split["input_genes"]
    with np.load(output / "inputs/public/prediction.npz", allow_pickle=False) as public:
        actual = {key: public[key].copy() for key in public.files}
    checks: dict[str, Any] = {}
    captured_warnings: list[str] = []
    for side, feature_key in [("source", "xf"), ("target", "yf")]:
        record = mapping[side]
        raw = checked_path(resources, record["path"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = anndata.read_h5ad(raw, backed="r")
            try:
                eligible = np.flatnonzero(
                    (data.obs["in_tissue"].to_numpy() == 1)
                    & (~data.obs["discard"].to_numpy(dtype=bool))
                )
                ids = data.obs_names.tolist()
                sid = record["sample_id"]
                rule = config["selection"]

                def ranked(indices: Any, prefix: str) -> list[int]:
                    return sorted(
                        map(int, indices),
                        key=lambda i: hashlib.sha256(
                            f"{prefix}|{sid}|{ids[i]}".encode("utf-8")
                        ).hexdigest(),
                    )

                chosen = ranked(eligible, rule["selection_prefix"])[: rule["nodes_per_section"]]
                rows = np.asarray(ranked(chosen, rule["anonymous_order_prefix"]))
                assert rows.tolist() == record["h5_rows"], "Independent sampling/order differs"
                assert [ids[i] for i in rows] == record["spot_ids"], "Original ID binding differs"
                order = np.argsort(rows)
                dense = data.X[rows[order], :].toarray()[np.argsort(order)].astype(np.float64)
                original_genes = data.var["gene_ids"].tolist()
                columns = {gene: i for i, gene in enumerate(original_genes)}
                dense = dense[:, [columns[g] for g in genes]]
                sparse_copy = load_npz(output / f"inputs/private/{side}_counts.npz")
                assert np.array_equal(dense, sparse_copy.toarray()), "Sparse copy changed values"
                train = dense[:, training]
                train = np.log1p(train * (10000.0 / train.sum(1))[:, None])
                if side == "source":
                    means = train.mean(0)
                    variance = ((train - means) ** 2).sum(0) / len(train)
                    ids_train = [genes[i] for i in training]
                    ranked_genes = sorted(
                        [i for i in range(len(training)) if variance[i] > 0],
                        key=lambda i: (-variance[i], ids_train[i]),
                    )[: config["genes"]["maximum_input_genes"]]
                    assert [ids_train[i] for i in ranked_genes] == selected_ids
                train_columns = {genes[i]: j for j, i in enumerate(training)}
                expected = train[:, [train_columns[g] for g in selected_ids]]
                delta = float(np.max(np.abs(expected - actual[feature_key])))
                bound = float(64 * np.finfo(np.float64).eps * max(1.0, float(abs(expected).max())))
                assert delta <= bound, "Independent normalized training features differ"
                held = dense[:, heldout]
                totals = held.sum(1)
                factors = np.zeros(len(totals))
                np.divide(10000.0, totals, out=factors, where=totals > 0)
                expected_held = np.log1p(held * factors[:, None])
                with np.load(output / "inputs/private/evaluation.npz", allow_pickle=False) as ev:
                    held_key = "xh" if side == "source" else "yh"
                    labels_key = "source_labels" if side == "source" else "target_labels"
                    assert np.allclose(expected_held, ev[held_key], rtol=0, atol=bound)
                    labels = data.obs["layer_guess_reordered"].iloc[rows].astype(str).tolist()
                    assert labels == ev[labels_key].tolist(), "Independent label binding differs"
                array = data.obs[["array_row", "array_col"]].iloc[rows].to_numpy()
                xy = np.column_stack((array[:, 1] / 2, np.sqrt(3) * array[:, 0] / 2))
                coordinate_key = "xz" if side == "source" else "yz"
                assert np.array_equal(xy, actual[coordinate_key]), "Array coordinates differ"
                checks[side] = {
                    "status": "PASS",
                    "eligible": len(eligible),
                    "selected": len(rows),
                    "sampling_and_order_equal": True,
                    "counts_exactly_equal": True,
                    "label_binding_equal": True,
                    "coordinates_exactly_equal": True,
                    "training_features_max_abs": delta,
                    "arithmetic_bound": bound,
                }
            finally:
                data.file.close()
            captured_warnings.extend(str(message.message) for message in caught)
    # The split itself is reconstructed from IDs, independently of generator indices.
    by_digest = sorted(
        range(len(genes)),
        key=lambda i: hashlib.sha256(
            f"{config['genes']['split_prefix']}|{genes[i]}".encode("utf-8")
        ).hexdigest(),
    )
    assert by_digest[: 4 * len(genes) // 5] == training
    assert by_digest[4 * len(genes) // 5 :] == heldout
    assert not set(selected_ids) & set(split["heldout_genes"])
    assert set(actual) == set(config["prediction_fields"])
    assert actual["genes"].tolist() == selected_ids
    checks["gene_split_and_public_whitelist"] = "PASS"
    return {"status": "PASS", "checks": checks, "reader_warnings": captured_warnings}


def prepare(output: Path, config_path: Path, resource_root: Path | None = None) -> dict[str, Any]:
    """Create new public/private inputs under user-authorized input preparation only."""
    config = json.loads(config_path.read_text("utf-8"))
    resources = ROOT if resource_root is None else resource_root.resolve()
    source_identity = verify_source_contract(ROOT, "dlpfc")
    raw_relative = config["raw_directory"]
    raw = checked_path(resources, raw_relative)
    selected_paths = [raw_relative + "/" + row["name"] for row in config["source_files"]]
    provider_files(ROOT, resources, "dlpfc", selected_paths)
    for entry in config["source_files"]:
        path = raw / entry["name"]
        if path.stat().st_size != entry["expected_size"] or sha256(path) != entry["sha256"]:
            raise ValueError("Input original differs from frozen scientific design")
    for folder in ["inputs/public", "inputs/private", "checks"]:
        (output / folder).mkdir(parents=True, exist_ok=False)
    save(
        output / "checks/audit_rules.json",
        {
            "scope": "Input generation, no graph/cost matrix/optimizer",
            "independent_arithmetic_bound": "64*float64_eps*max(1,max_abs_reference)",
            "identity_coordinates_counts": "exact equality",
        },
    )
    metadata, rows, counts = {}, {}, {}
    for side, sample in [("source", config["source_sample"]), ("target", config["target_sample"])]:
        path = raw / f"{sample}_preprocessed.h5"
        metadata[side] = read_metadata(path, sample)
        rows[side] = select_rows(metadata[side], config)
    genes = common_genes(metadata["source"].gene_ids, metadata["target"].gene_ids)
    if len(genes) != config["genes"]["expected_common_count"]:
        raise ValueError("Unexpected gene intersection")
    for side in metadata:
        raw_counts = selected_counts(metadata[side], rows[side])
        counts[side] = align_columns(raw_counts, metadata[side].gene_ids, genes)
        save_npz(output / f"inputs/private/{side}_counts.npz", counts[side])
    features = split_features(counts["source"], counts["target"], genes, config)
    if len(features["training"]) != config["genes"]["expected_training_count"]:
        raise ValueError("Training split size differs")
    if len(features["heldout"]) != config["genes"]["expected_heldout_count"]:
        raise ValueError("Heldout split size differs")
    public = {key: features[key] for key in ["xf", "yf"]}
    public.update(
        {
            "xz": array_coordinates(metadata["source"].array_coordinates[rows["source"]]),
            "yz": array_coordinates(metadata["target"].array_coordinates[rows["target"]]),
            "a": np.full(len(rows["source"]), config["capacity"]["value"], dtype=np.float64),
            "b": np.full(len(rows["target"]), config["capacity"]["value"], dtype=np.float64),
            "m": np.asarray(config["capacity"]["nominal_mass"], dtype=np.float64),
            "genes": np.asarray(features["input_genes"]),
        }
    )
    if set(public) != set(config["prediction_fields"]):
        raise ValueError("Unexpected predictor fields")
    with (output / "inputs/public/prediction.npz").open("xb") as stream:
        np.savez_compressed(stream, **public)
    public_hash = sha256(output / "inputs/public/prediction.npz")
    save(
        output / "checks/public_seal_before_labels.json",
        {
            "sha256": public_hash,
            "label_export_not_started": True,
        },
    )
    identity_map = {
        side: {
            "sample_id": meta.sample_id,
            "path": meta.path.relative_to(resources).as_posix(),
            "h5_rows": rows[side].tolist(),
            "spot_ids": [meta.spot_ids[i] for i in rows[side]],
        }
        for side, meta in metadata.items()
    }
    save(output / "inputs/private/identity_map.json", identity_map)
    save(
        output / "inputs/private/gene_split.json",
        {
            "common_genes": genes,
            "training_indices": features["training"].tolist(),
            "heldout_indices": features["heldout"].tolist(),
            "selected_common_indices": features["selected"].tolist(),
            **{key: features[key] for key in ["training_genes", "heldout_genes", "input_genes"]},
        },
    )
    with (output / "inputs/private/evaluation.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            xh=features["xh"],
            yh=features["yh"],
            source_labels=np.asarray(read_labels(metadata["source"].path, rows["source"])),
            target_labels=np.asarray(read_labels(metadata["target"].path, rows["target"])),
            genes=np.asarray(features["heldout_genes"]),
        )
    audit = independent_audit(output, config, resources)
    save(output / "checks/independent_input_audit.json", audit)
    if sha256(output / "inputs/public/prediction.npz") != public_hash:
        raise ValueError("Public input changed during private export/evaluation audit")
    shutil.copyfile(config_path, output / "effective_config.json")
    write_public_protocol(
        output, config, "Frozen DLPFC sampling and input preparation; no OT/GW solve."
    )
    save(output / "adapted_source_binding.json", source_identity)
    sources = [ROOT / relative for relative in source_identity]
    sources += [ROOT / "code/configs/public_input_source_identities.json"]
    with zipfile.ZipFile(output / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.relative_to(ROOT).as_posix())
    return {
        "status": "INPUTS_PASS_INDEPENDENT_AUDIT_PASS",
        "ot_calls": 0,
        "training_calls": 0,
        "graphs_constructed": False,
        "source_shape": list(public["xf"].shape),
        "target_shape": list(public["yf"].shape),
        "heldout_genes": len(features["heldout_genes"]),
        "nominal_mass": float(public["m"]),
        "public_sha256": public_hash,
        "public_numeric_bytes": sum(v.nbytes for v in public.values()),
        "scientific_result": False,
        "versions": {
            key: importlib.metadata.version(key) for key in ["numpy", "scipy", "h5py", "anndata"]
        },
        "independence_limit": (
            "File-role isolation, not OS isolation; published labels partly expression-assisted"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-authorized", action="store_true", required=True)
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    if not args.prepare_authorized:
        return 2
    output = new_artifact_directory(args.output_root.resolve(), "research", "p08_dlpfc_reference")
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler(output / "preparation.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config = ROOT / "code/configs/p08_dlpfc_reference_comparison_v1.json"
    try:
        result = prepare(output, config, args.resource_root)
        save(output / "input_contract.json", result)
        logging.info("Input preparation passed: %s", output.relative_to(args.output_root.resolve()))
        logging.shutdown()
        files = {
            p.relative_to(output).as_posix(): sha256(p) for p in output.rglob("*") if p.is_file()
        }
        save(output / "input_manifest.json", {"self_excluded": True, "files": files})
        return 0
    except Exception as error:
        logging.exception("Input preparation failed; no automatic retry")
        save(output / "failure.json", {"error": str(error), "ot_calls": 0})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
