"""Seal frozen real inputs and audit them; no graph construction or solver invocation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
import psutil  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial import cKDTree  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.p07_contracts import load_prediction, save_prediction  # noqa: E402
from paper2_alignment.p07_evaluation import save_evaluation  # noqa: E402
from paper2_alignment.p07_execution import (  # noqa: E402
    execution_plan,
    resource_budget,
    resource_gate,
)
from paper2_alignment.p07_inputs import make_fixture_pair  # noqa: E402
from public_input_provenance import write_public_protocol  # noqa: E402
from public_mouse_inputs import read_public_mouse  # noqa: E402


def write_json(path: Path, value: Any) -> None:
    """New evidence only; forbid overwriting a partial or completed preparation."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def prepare(output: Path, resource_root: Path | None = None) -> dict[str, Any]:
    """Apply the frozen generator to pinned provider bytes without an approval log.

    The historical function name make_fixture_pair is retained. Public predictor
    inputs exclude original barcodes, identity maps and the shared mask.
    """
    config = json.loads((ROOT / "code/configs/p07_mouse_engineering_v1.json").read_text())
    providers = ROOT if resource_root is None else resource_root.resolve()
    raw, provider_identity = read_public_mouse(ROOT, providers)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "public").mkdir()
    (output / "private").mkdir()
    write_public_protocol(output, config, "Frozen same-slice Mouse Brain input generation; no fit.")
    write_json(output / "provider_input_manifest.json", provider_identity)
    cases: list[dict[str, Any]] = []
    for complete in (True, False):
        name = "complete" if complete else "partial"
        pair, private = make_fixture_pair(raw, complete=complete)
        save_prediction(pair, output / "public" / (name + ".npz"))
        save_evaluation(private, output / "private" / (name + ".json"))
        points = np.asarray(private.true_pairs(), dtype=np.int64)
        weight = float(pair.source.capacities[0])
        # Sparse reference entries, never an initializer for any predictor.
        with (output / "private" / (name + "_reference.npz")).open("xb") as stream:
            np.savez_compressed(stream, pairs=points, weights=np.full(len(points), weight))
        nx, ny = len(pair.source.node_index), len(pair.target.node_index)
        budget = resource_budget(nx, ny, len(pair.gene_ids))
        cases.append(
            {
                "case": name,
                "source_nodes": nx,
                "target_nodes": ny,
                "genes": len(pair.gene_ids),
                "mass": pair.mass,
                "node_capacity": weight,
                "source_capacity_sum": float(pair.source.capacities.sum()),
                "target_capacity_sum": float(pair.target.capacities.sum()),
                "common_spacing_pixels": pair.common_spacing_pixels,
                "budget": budget,
            }
        )
        del pair, private
    raw_bytes = raw.counts.data.nbytes + raw.counts.indices.nbytes + raw.counts.indptr.nbytes
    del raw
    available = int(psutil.virtual_memory().available)
    resources = {
        "available_ram_snapshot_bytes": available,
        "physical_ram_bytes": int(psutil.virtual_memory().total),
        "free_disk_bytes": int(psutil.disk_usage(str(ROOT)).free),
        "raw_csr_bytes": raw_bytes,
        "case_gates": {item["case"]: resource_gate(item["budget"], available) for item in cases},
        "warning": "Preparation snapshot only; recheck before every formal launch.",
    }
    write_json(output / "public/case_metadata.json", cases)
    write_json(output / "execution_plan.json", execution_plan())
    write_json(output / "resource_assessment.json", resources)
    binding = {
        "status": "SEALED_INPUTS_NOT_EXPERIMENT_RESULTS",
        "input_binding_scope": "bundle_relative",
        "protocol": "protocol.md",
        "protocol_sha256": sha256(output / "protocol.md"),
        "source_manifest": "provider_input_manifest.json",
        "source_manifest_sha256": sha256(output / "provider_input_manifest.json"),
        "files": {
            p.relative_to(output).as_posix(): sha256(p) for p in output.rglob("*") if p.is_file()
        },
        "private_information": "private/* is evaluator/generator only, not predictor input",
        "known_mass": "Scalar oracle total mass only; true support remains private.",
        "scientific_results": False,
    }
    write_json(output / "seal_manifest.json", binding)
    return {"status": "PASS", "cases": cases, "resources": resources}


def audit(output: Path, inputs: Path, resource_root: Path | None = None) -> dict[str, Any]:
    """Independent saved-input audit, reconstructing crops and expressions from raw counts.

    Does not call the generator, choose parameters, build a graph or score any plan.
    Uses the private mapping only for audit; nothing is returned to a predictor.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    binding = json.loads((inputs / "seal_manifest.json").read_text(encoding="utf-8"))
    if binding.get("input_binding_scope") == "bundle_relative":
        for key in ("protocol", "source_manifest"):
            if sha256(inputs / binding[key]) != binding[key + "_sha256"]:
                raise ValueError("Public input binding changed after preparation.")
    for relative, digest in binding["files"].items():
        path = (inputs / relative).resolve()
        if not path.is_relative_to(inputs.resolve()) or sha256(path) != digest:
            raise ValueError("Sealed artifact is missing, changed or outside its input directory.")
    raw, _ = read_public_mouse(ROOT, ROOT if resource_root is None else resource_root.resolve())
    totals = np.asarray(raw.counts.sum(axis=1), dtype=np.float64).ravel()
    eligible = np.flatnonzero((raw.in_tissue == 1) & (totals > 0))
    columns = raw.array_columns[eligible]
    low, high = int(columns.min()), int(columns.max())
    expected_x = eligible[4 * (columns - low) <= 3 * (high - low)]
    expected_y = eligible[4 * (columns - low) >= high - low]
    genes = {gene: i for i, gene in enumerate(raw.gene_ids)}
    checks = []
    for name in ("complete", "partial"):
        pair = load_prediction(inputs / "public" / (name + ".npz"))
        private = json.loads((inputs / "private" / (name + ".json")).read_text())
        ix = np.asarray(private["source_parent_rows"], dtype=np.int64)
        iy = np.asarray(private["target_parent_rows"], dtype=np.int64)
        np.testing.assert_array_equal(np.sort(ix), expected_x)
        np.testing.assert_array_equal(np.sort(iy), expected_x if name == "complete" else expected_y)
        for side, rows, view in (("source", ix, pair.source), ("target", iy, pair.target)):
            assert private[side + "_barcodes"] == [raw.barcodes[i] for i in rows]
            np.testing.assert_array_equal(private[side + "_parent_xy"], raw.coordinates[rows])
            selected = [genes[g] for g in pair.gene_ids]
            counts = raw.counts[rows][:, selected].toarray().astype(np.float64)
            expected = np.log1p(counts * (10000.0 / totals[rows, None]))
            np.testing.assert_array_equal(view.features, expected)
        import hashlib

        for side, rows in (("source", ix), ("target", iy)):
            digests = [
                hashlib.sha256(
                    f"p07-order-v1|{side}|{raw.sample_id}|{raw.barcodes[i]}".encode()
                ).hexdigest()
                for i in rows
            ]
            assert digests == sorted(digests)
        # Independent algebraic sparse variance audit; it does not select a new list.
        source_log = raw.counts[ix].astype(np.float64)
        source_log.data = np.log1p(
            source_log.data * np.repeat(10000.0 / totals[ix], np.diff(source_log.indptr))
        )
        mean = np.asarray(source_log.mean(axis=0)).ravel()
        var = np.asarray(source_log.multiply(source_log).mean(axis=0)).ravel() - mean**2
        indices = sorted(range(len(genes)), key=lambda i: (-var[i], raw.gene_ids[i]))[:2000]
        assert pair.gene_ids == tuple(raw.gene_ids[i] for i in indices)
        spacing = float(
            np.median(cKDTree(raw.coordinates[ix]).query(raw.coordinates[ix], k=2)[0][:, 1])
        )
        assert spacing == pair.common_spacing_pixels
        np.testing.assert_array_equal(pair.source.coordinates, raw.coordinates[ix] / spacing)
        expected_target = raw.coordinates[iy][:, ::-1].copy()
        expected_target[:, 0] *= -1
        expected_target += spacing * np.array([10.0, -7.0])
        np.testing.assert_array_equal(pair.target.coordinates, expected_target / spacing)
        shared = set(ix) & set(iy)
        w = 1 / max(len(ix), len(iy))
        assert pair.mass == len(shared) * w
        assert np.all(pair.source.capacities == w) and np.all(pair.target.capacities == w)
        tx = {row: i for i, row in enumerate(iy)}
        expected_pairs = np.asarray([(i, tx[row]) for i, row in enumerate(ix) if row in tx])
        with np.load(inputs / "private" / (name + "_reference.npz"), allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["pairs"], expected_pairs)
            assert np.all(ref["weights"] == w)
        if name == "partial":
            # Same biological record must have the exact same per-spot features.
            for i, j in expected_pairs:
                np.testing.assert_array_equal(pair.source.features[i], pair.target.features[j])
        checks.append({"case": name, "status": "PASS", "shared_nodes_private_audit": len(shared)})
    result = {"status": "PASS", "cases": checks, "scope": "Saved input reconstruction only; no OT"}
    write_json(output / "audit.json", result)
    return result


def main() -> int:
    """Only two explicitly scoped commands; there is no alignment/training mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("prepare", "audit"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Existing outputs are protected, including incomplete attempts.")
    if args.task == "audit" and args.inputs is None:
        raise ValueError("Audit requires an explicit sealed input directory.")
    try:
        result = (
            prepare(output, args.resource_root)
            if args.task == "prepare"
            else audit(output, args.inputs, args.resource_root)
        )
        write_json(output / "result.json", result)
    except Exception as error:
        if output.is_dir() and not (output / "result.json").exists():
            write_json(
                output / "result.json",
                {"status": "FAIL", "type": type(error).__name__, "error": str(error)},
            )
        raise
    print(json.dumps({"status": result["status"], "task": args.task}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
