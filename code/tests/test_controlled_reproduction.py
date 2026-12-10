"""Known partial identities and input tampering exercise the public controlled chain."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from verify_controlled_missingness_noise import GEOMETRY, verify


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def controlled_fixture(tmp_path: Path) -> Path:
    """One exact two-of-four match; the other 47 cases preserve failed slots."""
    run = tmp_path / "controlled_001"
    methods = list(GEOMETRY) + [
        "distance_signature_ss",
        "expression_ot",
        "partial_fgw_050",
        "paste2_native",
    ]
    save_json(run / "config.json", {"nodes_per_side": 4, "methods": methods})
    entries: list[dict[str, Any]] = [{"case": f"fixture_{i}", "mass": 0.5} for i in range(48)]
    save_json(run / "entries.json", entries)
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    distances = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    rows = []
    seals: dict[str, dict[str, str]] = {
        "input_seal.json": {},
        "reference_seal.json": {},
        "prediction_seal.json": {},
    }
    for i, entry in enumerate(entries):
        case = entry["case"]
        work = run / "cases" / case
        (work / "inputs").mkdir(parents=True)
        arrays = {f"{side}_{kind}": distances for side in ("source", "target") for kind in "pse"}
        arrays.update(
            source_xy=xy,
            target_xy=xy,
            source_counts=np.tile([3, 1], (4, 1)),
            target_counts=np.tile([2, 2], (4, 1)),
        )
        input_file = work / "inputs" / (case + ".npz")
        np.savez_compressed(input_file, **arrays)
        reference = run / "reference" / (case + ".npz")
        reference.parent.mkdir(exist_ok=True)
        np.savez_compressed(reference, source_ids=[0, 1, 2, 3], target_ids=[0, 1, 4, 5])
        seals["input_seal.json"][input_file.relative_to(run).as_posix()] = sha(input_file)
        seals["reference_seal.json"][reference.relative_to(run).as_posix()] = sha(reference)
        for method in methods:
            row: dict[str, Any] = {"case": case, "method": method, "status": "FAILED"}
            if i == 0:
                directory = work / "cases" / f"{case}_{method}"
                directory.mkdir(parents=True)
                plan = directory / "plans.npz"
                np.savez_compressed(plan, selected=np.diag([0.25, 0.25, 0.0, 0.0]))
                seals["prediction_seal.json"][plan.relative_to(run).as_posix()] = sha(plan)
                row.update(
                    status="RETURNED",
                    identity_mass=1,
                    support_mass=1,
                    source_rejection_loss=0,
                    target_rejection_loss=0,
                    source_known_n=2,
                    target_known_n=2,
                    source_covered_known_n=2,
                    target_covered_known_n=2,
                    returned_geometric_loss=0,
                    identity_reference_loss=0,
                    objective_status="NOT_SEPARATED",
                )
                for group in ("all_nine", "four_arms"):
                    for side in ("source", "target"):
                        row[f"{group}_{side}_common_n"] = 2
                        row[f"{group}_{side}_common_error"] = 0
            rows.append(row)
    for name, seal in seals.items():
        save_json(run / name, seal)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (run / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    return run


def test_independent_partial_identity_and_failed_slots(controlled_fixture: Path) -> None:
    result = verify(controlled_fixture)
    assert result["configuration_slots"] == len(result["metrics"]) == 432
    assert result["all_stored_couplings_checked"] == 9
    returned = [row for row in result["metrics"] if row["status"] == "RETURNED"]
    assert len(returned) == 9
    assert all(row["identity_mass"] == row["support_mass"] == 1 for row in returned)
    assert all(row["exact_expression_pairs"] == 0 for row in result["expression_check"])


def test_independent_verifier_rejects_changed_scores(controlled_fixture: Path) -> None:
    path = controlled_fixture / "comparison.csv"
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    assert fields is not None
    rows[0]["identity_mass"] = "0.5"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError):
        verify(controlled_fixture)


def test_independent_verifier_rejects_changed_saved_plan(controlled_fixture: Path) -> None:
    path = next(controlled_fixture.glob("cases/*/cases/*/plans.npz"))
    path.write_bytes(b"tampered coupling")
    with pytest.raises(AssertionError):
        verify(controlled_fixture)


@pytest.mark.paste2
@pytest.mark.parametrize("tamper", [False, True])
def test_raw_provider_root_never_redirects_derived_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: bool
) -> None:
    import run_controlled_missingness_noise as runner

    package, resources = tmp_path / "package", tmp_path / "providers"
    run = package / "runs/research/controlled_001"
    run.mkdir(parents=True)
    raw_relative = "data/raw/dlpfc/pair/151674_preprocessed.h5"
    raw = resources / raw_relative
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"pinned provider fixture")
    save_json(
        package / "code/configs/data_sources.json",
        {
            "files": [
                {
                    "path": raw_relative,
                    "family": "dlpfc",
                    "bytes": raw.stat().st_size,
                    "sha256": sha(raw),
                }
            ]
        },
    )
    parent = package / "runs/research/endpoint_full_baselines_001"
    for name in ("input_seal.json", "reference_seal.json"):
        save_json(parent / name, {})
    graph = package / "runs/quality/bioinformatics_phase1_001/sealed_graphs/151674.npz"
    graph.parent.mkdir(parents=True)
    edge = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    np.savez_compressed(
        graph, xy=[[0, 0], [1, 0]], weights=edge.data, indices=edge.indices, indptr=edge.indptr
    )
    save_json(
        parent / "input_binding.json",
        {"151674_768": {"graph_sha256": sha(graph), "raw_counts_sha256": sha(raw)}},
    )
    config = package / "code/configs/controlled.json"
    save_json(
        config,
        {
            "parent_input_run": parent.relative_to(package).as_posix(),
            "sections": {"151674": {"raw_directory": "data/raw/dlpfc/pair"}},
        },
    )
    monkeypatch.setattr(runner, "ROOT", package)
    monkeypatch.setattr(runner, "CONFIG", config)

    class ReachedVerifiedMetadata(Exception):
        pass

    def stop_before_decode(path: Path, sample: str) -> Any:
        assert path == raw and sample == "151674"
        raise ReachedVerifiedMetadata

    monkeypatch.setattr(runner, "read_metadata", stop_before_decode)
    if tamper:
        raw.write_bytes(b"X" + raw.read_bytes()[1:])
        with pytest.raises(ValueError, match="Public input identity differs"):
            runner.prepare(run, resources)
    else:
        with pytest.raises(ReachedVerifiedMetadata):
            runner.prepare(run, resources)
    assert not (resources / "runs").exists()
    assert not (package / raw_relative).exists()
