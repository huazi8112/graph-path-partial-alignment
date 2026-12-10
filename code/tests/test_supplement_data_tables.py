"""Independent table-boundary checks, without manuscripts, data downloads or fitting."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from export_supplement_data_tables import export_tables
from paper2_alignment.supplement_data_tables import (
    ScientificInputs,
    build_natural_tables,
    controlled_diagnoses,
    number,
    one,
)


def test_missing_measurement_is_distinct_from_a_true_zero() -> None:
    assert number(None, 3) == "---"
    assert number("", 3) == "---"
    assert number(0, 3) == "0.000"
    assert number(-0.25, 2, signed=True) == "-0.25"
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="nonfinite"):
            number(value, 3)


def test_run_mapping_cannot_escape_the_selected_resource_root(tmp_path: Path) -> None:
    for relative in ("../other", "/absolute", "C:/outside", "bad\\path"):
        inputs = ScientificInputs(tmp_path, {"controlled": relative})
        with pytest.raises(ValueError):
            inputs.path("controlled", "comparison.csv")


def test_scientific_rows_must_be_unique_and_present() -> None:
    with pytest.raises(ValueError, match="found 0"):
        one([], roi=1)
    with pytest.raises(ValueError, match="found 2"):
        one([{"roi": 1}, {"roi": 1}], roi=1)


def test_exact_diagnosis_rejects_inconsistent_or_incomplete_evidence() -> None:
    row = {"case": "fixture", "method": "test", "objective_status": "REFERENCE_BEATEN"}
    record = {
        "case": "fixture",
        "method": "test",
        "delta": "0.1",
        "improvement_exact": "1/100000000000",
        "material_witness": True,
    }
    with pytest.raises(ValueError, match="classification differs"):
        controlled_diagnoses([row], [record])
    record["improvement_exact"] = "1/100"
    with pytest.raises(ValueError, match="120 unique"):
        controlled_diagnoses([row], [record])


def test_one_regional_table_uses_only_its_remapped_scientific_input(tmp_path: Path) -> None:
    resources = tmp_path / "resources"
    run = resources / "derived"
    run.mkdir(parents=True)
    path = run / "selected_contrasts.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "donor",
                "direction",
                "eligible_exposed_count",
                "same_pp",
                "same_ss",
                "coverage_pp",
                "coverage_ss",
            ]
        )
        for donor in ("Br8100", "Br5595"):
            for direction in ("source_to_target", "target_to_source"):
                writer.writerow([donor, direction, 10, 0.5, 0.25, 0.8, 0.6])
    output = export_tables(resources, tmp_path / "outputs", {8}, {"regional": "derived"})
    receipt = json.loads((output / "table_index.json").read_text(encoding="utf-8"))
    assert [row["path"] for row in receipt["scientific_inputs"]] == [
        "derived/selected_contrasts.csv"
    ]
    assert [row["number"] for row in receipt["tables"]] == [8]
    assert receipt["tables"][0]["rows"] == 4
    with pytest.raises(ValueError, match="Unknown"):
        export_tables(resources, tmp_path / "other", {8}, {"regioanl": "derived"})


def test_controlled_export_joins_columns_by_name(tmp_path: Path) -> None:
    folder = tmp_path / "fresh"
    folder.mkdir()
    with (folder / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "score", "case"])
        writer.writerows(["method_a", "0.125", f"case_{i}"] for i in range(432))
    result, _ = build_natural_tables(
        tmp_path, {22}, {"controlled": "fresh"}, columns={22: ["case", "method", "score"]}
    )
    assert result[22][0] == ["case_0", "method_a", "0.125"]
    with pytest.raises(ValueError, match="columns differ"):
        build_natural_tables(tmp_path, {22}, {"controlled": "fresh"}, columns={22: ["case"]})
