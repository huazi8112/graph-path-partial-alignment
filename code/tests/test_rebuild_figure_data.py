"""Independent small checks of plotting queries and display-only label alignment."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import rebuild_merfish_results_figure as merfish
import render_controlled_scale_figure as scale_figure


def test_conditional_queries_keep_native_units_and_lowest_index_ties() -> None:
    source = np.array([[0.0, 0.0], [2.0, 0.0]])
    target = np.array([[2.0, 4.0], [4.0, 4.0]])
    query, errors, covered = merfish.query_plan(
        np.diag([0.5, 0.5]),
        source,
        target,
        np.array([[1.0, 0.0], [2.0, 0.0]]),
        np.array([[3.0, 4.0], [4.0, 4.0]]),
        10.0,
    )
    np.testing.assert_array_equal(query, target)
    np.testing.assert_array_equal(errors, [0.1, 0.0])
    assert covered.tolist() == [True, True]


def test_zero_query_mass_is_explicit_abstention_and_invalid_scale_fails() -> None:
    points = np.array([[0.0, 0.0], [2.0, 0.0]])
    query, errors, covered = merfish.query_plan(
        np.diag([0.5, 0.0]), points, points, points, points, 1.0
    )
    assert covered.tolist() == [True, False]
    assert np.isnan(query[1]).all() and np.isnan(errors[1])
    for scale in [0.0, -1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            merfish.query_plan(np.eye(2), points, points, points, points, scale)


def test_current_endpoint_report_is_sealed_instead_of_pinning_an_old_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs/research/endpoint_001"
    run.mkdir(parents=True)
    report = run / "independent_verification.json"
    value = {"certified_hard_witnesses": [], "seconds": 0.12345}
    report.write_text(json.dumps(value), encoding="utf-8")
    seal = run / "sha256_manifest.json"
    seal.write_text(
        json.dumps({report.name: hashlib.sha256(report.read_bytes()).hexdigest()}), "utf-8"
    )
    monkeypatch.setattr(scale_figure, "ROOT", tmp_path)
    monkeypatch.setattr(scale_figure, "ENDPOINT", run)
    actual, inputs = scale_figure._bound_witness_report()
    assert actual == value and inputs == [report, seal]
    report.write_text(json.dumps({**value, "seconds": 99.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        scale_figure._bound_witness_report()


def test_transferred_labels_require_exact_id_and_coordinate_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "package"
    config = package / "code/configs"
    config.mkdir(parents=True)
    raw = tmp_path / "labels.csv.gz"
    with gzip.open(raw, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["", "center_x", "center_y", "structure_id", "acronym"])
        writer.writerows([["a", 1, 2, 1, "R1"], ["b", 3, 4, 0, "bg"], ["c", 5, 6, 997, "root"]])
    ontology = tmp_path / "ontology.csv"
    with ontology.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "structure_id_path", "name"])
        writer.writerows(
            [[1, "/997/315/1/", "region layer 1"], [0, "/0/", "background"], [997, "/997/", "root"]]
        )
    records = []
    for path, role in [
        (raw, "public_transferred_atlas_display_context"),
        (ontology, "public_atlas_ontology"),
    ]:
        records.append(
            {
                "family": "merfish",
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "input_role": role,
            }
        )
    (config / "data_sources.json").write_text(json.dumps({"files": records}), "utf-8")
    monkeypatch.setattr(merfish, "PACKAGE", package)
    xy, ids = np.array([[1, 2], [3, 4], [5, 6]]), np.array(["a", "b", "c"])
    groups, layers, _ = merfish.atlas_labels(xy, ids, tmp_path)
    assert groups.tolist() == [0, 10, 10] and layers.tolist() == [0, -1, -1]
    with pytest.raises(ValueError, match="ID order"):
        merfish.atlas_labels(xy, ids[::-1], tmp_path)
    with pytest.raises(ValueError, match="coordinates differ"):
        merfish.atlas_labels(xy + 1, ids, tmp_path)


@pytest.mark.parametrize(
    ("verification_run", "legacy_attribution"),
    [(Path("runs/quality/merfish_complete_verification_002"), False), (None, True)],
)
def test_s7_forwards_explicit_verification_or_legacy_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    verification_run: Path | None,
    legacy_attribution: bool,
) -> None:
    """S7 must use the selected independently checked MERFISH producer."""
    import rebuild_common_baseline_supplement as supplement

    seen: dict[str, Any] = {}
    binding = tmp_path / "independent_report.json"
    regional_binding = tmp_path / "regional_scores.json"
    stats = {
        "original_selected_readouts": [{"method": "preserved"}],
        "common_sets": {"supplied_100": [0, 1]},
    }

    def selected_arrays(
        root: Path,
        provider: Path | None,
        verification: Path | None = None,
        *,
        legacy_attribution: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
        seen.update(
            root=root, provider=provider, verification=verification, legacy=legacy_attribution
        )
        return {}, stats, [binding]

    def regions(root: Path) -> tuple[dict[str, Any], list[Path]]:
        assert root == tmp_path.resolve()
        return {"regional": "preserved"}, [regional_binding]

    monkeypatch.setattr(supplement, "rebuild_arrays", selected_arrays)
    monkeypatch.setattr(supplement, "regional_data", regions)
    provider = tmp_path / "provider"
    data, regional, sources = supplement.rebuild_data(
        tmp_path, provider, verification_run, legacy_attribution=legacy_attribution
    )
    assert seen == {
        "root": tmp_path,
        "provider": provider,
        "verification": verification_run,
        "legacy": legacy_attribution,
    }
    assert data == {
        "selected": stats["original_selected_readouts"],
        "common_sets": stats["common_sets"],
    }
    assert regional == {"regional": "preserved"}
    assert sources == [binding, regional_binding]
