"""Selection/evaluation fixtures never read actual molecular or annotation data."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from run_merfish_molecular_information import choose_maps, evaluate_selections, fixed_maps


def test_selection_never_uses_reference_error_or_truth_tie_break() -> None:
    rows = [
        {"map_id": "first", "density": 0.1, "development_error": 0.8},
        {"map_id": "second", "density": 0.1 + 5e-13, "development_error": 0.01},
    ]
    selected = choose_maps(rows, ["density"], 1e-12)[0]
    assert (
        selected["selected_map_ids"] == ["first", "second"] and selected["first_map_id"] == "first"
    )


def test_all_tie_error_summaries_retain_bad_first_and_better_alternative() -> None:
    maps = [
        {"map_id": "a", "model": "fixture", "seed_index": 1, "parity": -1},
        {"map_id": "b", "model": "fixture", "seed_index": 2, "parity": 1},
    ]
    errors = [
        {
            "map_id": item["map_id"],
            "annotation_index": i,
            "development_error_target_diagonal": error,
        }
        for item, error in zip(maps, [0.4, 0.1])
        for i in range(13)
    ]
    selected = [
        {
            "scorer": "fixture",
            "minimum_loss": 0.0,
            "selected_map_ids": ["a", "b"],
            "first_map_id": "a",
            "optimum_count": 2,
        }
    ]
    _, rows = evaluate_selections(selected, maps, errors)
    row = rows[0]
    assert row["first_parity"] == -1
    assert np.isclose(row["tie_best_mean_error"], 0.1)
    assert np.isclose(row["tie_worst_mean_error"], 0.4)
    assert np.isclose(row["tie_record_average_mean_error"], 0.25)


def test_unique_own_loss_winner_may_have_worse_reference_and_is_kept() -> None:
    selected = choose_maps(
        [{"map_id": "bad_reference", "rna": 0.01}, {"map_id": "good_reference", "rna": 0.2}],
        ["rna"],
        1e-12,
    )[0]
    assert selected["selected_map_ids"] == ["bad_reference"]


def test_fixed_map_pool_preserves_duplicate_geometries_and_record_ids(tmp_path: Path) -> None:
    prediction = {
        "identity": {"image_loss": 0.3},
        "similarity": {"source_centroid": [1.0, 2.0], "target_centroid": [3.0, 4.0]},
    }
    (tmp_path / "predictions.json").write_text(json.dumps(prediction), encoding="utf-8")
    (tmp_path / "input_bindings.json").write_text(
        json.dumps({"target": {"native_frame_diagonal": 10.0}}), encoding="utf-8"
    )
    rows: list[dict[str, Any]] = []
    for model in ["similarity", "affine"]:
        for seed, parity in [(28, 1), (64, 1), (100, -1), (103, -1)]:
            rows.append(
                {
                    "model": model,
                    "seed_index": seed,
                    "parity": parity,
                    "parameters": json.dumps([0.0] * (6 if model == "affine" else 4)),
                    "endpoint_loss": 0.1,
                }
            )
    with (tmp_path / "optimizer_results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    maps = fixed_maps(tmp_path)
    assert len(maps) == 9 and maps[0]["map_id"] == "identity"
    assert maps[-1]["map_id"] == "affine_seed_103"
    np.testing.assert_array_equal(maps[1]["A"], maps[2]["A"])
    assert maps[1]["map_id"] != maps[2]["map_id"]
