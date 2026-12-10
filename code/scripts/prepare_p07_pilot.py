"""One frozen identity-hash subset of sealed P07 inputs; no graph or solver is imported."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256
from public_input_provenance import checked_path, write_public_protocol

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402

from paper2_alignment.p07_contracts import (  # noqa: E402
    PredictionPair,
    PredictionView,
    immutable,
    load_prediction,
    save_prediction,
)
from paper2_alignment.p07_evaluation import EvaluationMap, save_evaluation  # noqa: E402
from paper2_alignment.p07_execution import resource_budget  # noqa: E402


def choose_identities(
    identities: set[str], count: int, sample_id: str, prefix: str
) -> tuple[str, ...]:
    """Select once by full SHA-256, without expression, coordinates or overlap classes."""
    if count < 1 or count > len(identities):
        raise ValueError("Requested sample count outside the fixed mother identity universe.")
    keys = {
        item: hashlib.sha256(f"{prefix}|{sample_id}|{item}".encode("utf-8")).hexdigest()
        for item in identities
    }
    if len(set(keys.values())) != len(keys):
        raise ValueError("Digest collision; no alternate selection rule.")
    return tuple(sorted(identities, key=keys.__getitem__)[:count])


def load_private(path: Path) -> EvaluationMap:
    """Generator/audit only; this file is never passed to ordinary predictors."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return EvaluationMap(
        tuple(data["source_barcodes"]),
        tuple(data["target_barcodes"]),
        immutable(np.asarray(data["source_parent_xy"], dtype=np.float64)),
        immutable(np.asarray(data["target_parent_xy"], dtype=np.float64)),
        tuple(data["source_parent_rows"]),
        tuple(data["target_parent_rows"]),
    )


def subset_case(
    pair: PredictionPair, private: EvaluationMap, chosen: set[str], *, complete: bool
) -> tuple[PredictionPair, EvaluationMap]:
    """Retain frozen parent row order/features/coordinates; recompute only capacities and m."""
    ix = np.asarray(
        [i for i, identity in enumerate(private.source_barcodes) if identity in chosen],
        dtype=np.int64,
    )
    iy = np.asarray(
        [i for i, identity in enumerate(private.target_barcodes) if identity in chosen],
        dtype=np.int64,
    )
    ids_x, ids_y = tuple(private.source_barcodes[i] for i in ix), tuple(
        private.target_barcodes[i] for i in iy
    )
    shared = set(ids_x) & set(ids_y)
    if min(len(ix), len(iy)) < 13 or not shared:
        raise ValueError("Fixed sample has too few nodes/shared identities; no resampling.")
    if not complete and (len(shared) == len(ix) or len(shared) == len(iy)):
        raise ValueError("Fixed partial sample lacks positive/negative support labels.")
    if complete and set(ids_x) != set(ids_y):
        raise ValueError("Positive control must be two copies of the selected source crop.")
    weight = 1.0 / max(len(ix), len(iy))

    def view(parent: PredictionView, indices: np.ndarray) -> PredictionView:
        return PredictionView(
            immutable(parent.features[indices]),
            immutable(parent.coordinates[indices]),
            immutable(np.full(len(indices), weight)),
            immutable(np.arange(len(indices), dtype=np.int64)),
        )

    result = PredictionPair(
        view(pair.source, ix),
        view(pair.target, iy),
        pair.gene_ids,
        len(shared) * weight,
        pair.common_spacing_pixels,
    )
    result.validate()
    evaluation = EvaluationMap(
        ids_x,
        ids_y,
        immutable(private.source_parent_xy[ix]),
        immutable(private.target_parent_xy[iy]),
        tuple(private.source_parent_rows[i] for i in ix),
        tuple(private.target_parent_rows[i] for i in iy),
    )
    return result, evaluation


def prepare(
    output: Path, config_path: Path | None = None, parent_bundle: Path | None = None
) -> dict[str, Any]:
    """Save one fixed hash subset; default 600 behavior retained, explicit 300 is separate."""
    config_path = config_path or ROOT / "code/configs/p07_mouse_pilot_600_v1.json"
    if not config_path.resolve().is_relative_to(ROOT / "code/configs"):
        raise ValueError("Subset configuration must remain in project configs.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    parent = (ROOT / config["parent_bundle"] if parent_bundle is None else parent_bundle).resolve()
    parent_seal = sha256(parent / "seal_manifest.json")
    parent_manifest = json.loads((parent / "seal_manifest.json").read_text(encoding="utf-8"))
    for relative, digest in parent_manifest["files"].items():
        path = (parent / relative).resolve()
        if not path.is_relative_to(parent) or sha256(path) != digest:
            raise ValueError("Frozen parent input artifact changed.")
    private_partial = load_private(parent / "private/partial.json")
    universe = set(private_partial.source_barcodes) | set(private_partial.target_barcodes)
    if len(universe) != config["expected_parent_union"]:
        raise ValueError("Unexpected mother identity universe.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "public").mkdir()
    (output / "private").mkdir()
    write_public_protocol(output, config, "Frozen identity-hash600mother subset; no graph or fit.")
    preflight = {
        "config_sha256": sha256(config_path),
        "protocol_sha256": sha256(output / "protocol.md"),
        "preparation_source_sha256": sha256(Path(__file__)),
        "parent_seal_sha256": parent_seal,
    }
    write_json(output / "freeze_binding.json", preflight)
    chosen = choose_identities(
        universe, config["mother_spot_count"], config["sample_id"], config["sampling_prefix"]
    )
    write_json(
        output / "private/sampling.json", {"rule": config, "ordered_selected_identities": chosen}
    )
    rows = []
    for case in ("complete", "partial"):
        parent_pair = load_prediction(parent / "public" / (case + ".npz"))
        private = load_private(parent / "private" / (case + ".json"))
        pair, evaluation = subset_case(
            parent_pair, private, set(chosen), complete=case == "complete"
        )
        if (
            len(pair.gene_ids) != config["selected_genes"]
            or pair.common_spacing_pixels != config["source_spacing_pixels"]
        ):
            raise ValueError("Frozen expression or common spacing changed.")
        save_prediction(pair, output / "public" / (case + ".npz"))
        save_evaluation(evaluation, output / "private" / (case + ".json"))
        nx, ny = len(pair.source.node_index), len(pair.target.node_index)
        rows.append(
            {
                "case": case,
                "source_nodes": nx,
                "target_nodes": ny,
                "genes": len(pair.gene_ids),
                "mass": pair.mass,
                "node_capacity": float(pair.source.capacities[0]),
                "budget": resource_budget(nx, ny, len(pair.gene_ids)),
            }
        )
    write_json(output / "public/case_metadata.json", rows)
    write_json(output / "config_snapshot.json", config)
    source_path = checked_path(parent, parent_manifest["source_manifest"])
    if sha256(source_path) != parent_manifest["source_manifest_sha256"]:
        raise ValueError("Parent public-provider identity changed.")
    write_json(output / "provider_input_manifest.json", json.loads(source_path.read_text("utf-8")))
    manifest = {
        "kind": f"mouse_pilot_{config['mother_spot_count']}",
        "input_binding_scope": "bundle_relative",
        "protocol": "protocol.md",
        "protocol_sha256": preflight["protocol_sha256"],
        "source_manifest": "provider_input_manifest.json",
        "source_manifest_sha256": sha256(output / "provider_input_manifest.json"),
        "parent_bundle": (
            config["parent_bundle"] if parent_bundle is None else "explicit --parent"
        ),
        "parent_seal_sha256": parent_seal,
        "scope": (
            f"{config['mother_spot_count']} mother identities; "
            "smaller per-view sets; same-slice exploratory pilot"
        ),
        "numerical_design": "config_snapshot.json",
        "numerical_design_sha256": sha256(output / "config_snapshot.json"),
        "files": {
            p.relative_to(output).as_posix(): sha256(p) for p in output.rglob("*") if p.is_file()
        },
    }
    write_json(output / "seal_manifest.json", manifest)
    return {"status": "PASS", "cases": rows, "selected_mother_identities": len(chosen)}


def write_json(path: Path, value: Any) -> None:
    """Exclusive UTF-8 JSON write; no existing input/result replacement."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def main() -> int:
    """Input generation only; no OT, graph or evaluation performance computation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Expected a new explicitly selected output bundle.")
    result = prepare(output, args.config, args.parent)
    write_json(output / "preparation_result.json", result)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
