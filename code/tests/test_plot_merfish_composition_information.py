"""Invented report fixtures only; no natural fields, errors or annotations are opened."""

import csv
import json
from pathlib import Path

import pytest

from paper2_alignment.publication_figures import load_profile
from plot_merfish_composition_information import (
    FROZEN_REQUIRED,
    MAP_IDENTITIES,
    SCORERS,
    _display_delta,
    load_saved_composition_plot,
    render_merfish_composition_information,
)
from project_runtime import sha256


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _refreeze(run: Path) -> None:
    _json(run / "scores_frozen.json", {name: sha256(run / name) for name in FROZEN_REQUIRED})


def _fixture(run: Path, all_ties: bool = False) -> None:
    maps = [
        dict(zip(("map_id", "model", "seed_index", "parity"), identity))
        for identity in MAP_IDENTITIES
    ]
    _json(run / "status.json", {"execution": "PASS"})
    _json(
        run / "effective_config.json",
        {
            "map_ids": [r["map_id"] for r in maps],
            "scorers": list(SCORERS),
            "genes": 483,
            "tie_atol": 1e-12,
        },
    )
    _json(run / "fixed_maps.json", maps)
    scores = [
        dict(row, **{name: 0.2 if all_ties or i < 2 else 0.4 for name in SCORERS})
        for i, row in enumerate(maps)
    ]
    _csv(run / "candidate_scores.csv", scores)
    _csv(
        run / "directional_diagnostics.csv",
        [
            {"map_id": row["map_id"], "forward_coverage": i / 8, "reverse_coverage": 1 - i / 8}
            for i, row in reversed(list(enumerate(maps)))
        ],
    )
    _csv(
        run / "candidate_development_errors.csv",
        [
            dict(
                row,
                seed_index="" if row["seed_index"] is None else row["seed_index"],
                development_mean_error=0.6 - i * 0.02,
                development_median_error=0.5,
                development_maximum_error=1.0,
            )
            for i, row in reversed(list(enumerate(maps)))
        ],
    )
    # CSV uses an empty seed for identity, while fixed JSON retains null.
    scores[0]["seed_index"] = ""
    _csv(run / "candidate_scores.csv", scores)
    selected = maps if all_ties else maps[:2]
    _json(
        run / "selected_maps.json",
        [
            {
                "scorer": name,
                "minimum_loss": 0.2,
                "selected_map_ids": [row["map_id"] for row in selected],
                "first_map_id": "identity",
                "optimum_count": len(selected),
            }
            for name in SCORERS
        ],
    )
    _refreeze(run)


def test_loader_keeps_all_original_rows_and_joins_unsorted_coverages_errors(tmp_path: Path) -> None:
    _fixture(tmp_path)
    saved = load_saved_composition_plot(tmp_path)
    assert tuple(r.map_id for r in saved.scores) == tuple(row[0] for row in MAP_IDENTITIES)
    assert all(r.selected_ids == ("identity", "similarity_seed_028") for r in saved.selections)
    assert {r.map_id: r.forward for r in saved.coverage}["identity"] == 0
    assert {r.map_id: r.mean for r in saved.errors}["affine_seed_103"] == 0.6 - 8 * 0.02
    assert _display_delta(0) == "0.000000" and _display_delta(1e-13) != "0.000000"


def test_all_ties_retained_and_dropped_tie_rejected(tmp_path: Path) -> None:
    _fixture(tmp_path, all_ties=True)
    saved = load_saved_composition_plot(tmp_path)
    assert all(len(row.selected_ids) == 9 for row in saved.selections)
    path = tmp_path / "selected_maps.json"
    selected = json.loads(path.read_text(encoding="utf-8"))
    selected[0]["selected_map_ids"] = ["identity"]
    selected[0]["optimum_count"] = 1
    _json(path, selected)
    _refreeze(tmp_path)
    with pytest.raises(ValueError, match="tolerance tie"):
        load_saved_composition_plot(tmp_path)


def test_nonpass_status_stops_before_results_or_figure_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs/research/fixture_001"
    run.mkdir(parents=True)
    _json(run / "status.json", {"execution": "FAIL"})
    monkeypatch.setattr(
        "plot_merfish_composition_information.next_artifact_path",
        lambda *args: pytest.fail("Failed runs must not allocate figures."),
    )
    with pytest.raises(ValueError, match="PASS"):
        render_merfish_composition_information(tmp_path, run, load_profile())
    assert not (run / "candidate_scores.csv").exists()


def test_frozen_hash_change_rejected_before_parsing_new_values(tmp_path: Path) -> None:
    _fixture(tmp_path)
    path = tmp_path / "candidate_scores.csv"
    path.write_text("not a result table", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen artifact changed"):
        load_saved_composition_plot(tmp_path)


def test_changed_map_order_and_wrong_metadata_join_rejected(tmp_path: Path) -> None:
    _fixture(tmp_path)
    path = tmp_path / "candidate_scores.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[1], rows[2] = rows[2], rows[1]
    _csv(path, rows)
    _refreeze(tmp_path)
    with pytest.raises(ValueError, match="identities/order"):
        load_saved_composition_plot(tmp_path)
    _fixture(tmp_path)
    path = tmp_path / "candidate_development_errors.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["parity"] = "1"
    _csv(path, rows)
    with pytest.raises(ValueError, match="exact map/model/seed/parity"):
        load_saved_composition_plot(tmp_path)


def test_nonfinite_coverage_and_duplicate_error_ids_rejected(tmp_path: Path) -> None:
    _fixture(tmp_path)
    path = tmp_path / "directional_diagnostics.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["forward_coverage"] = "nan"
    _csv(path, rows)
    _refreeze(tmp_path)
    with pytest.raises(ValueError, match="finite"):
        load_saved_composition_plot(tmp_path)
    _fixture(tmp_path)
    path = tmp_path / "candidate_development_errors.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[-1] = rows[0]
    _csv(path, rows)
    with pytest.raises(ValueError, match="nine uniquely"):
        load_saved_composition_plot(tmp_path)
