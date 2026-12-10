"""Independent small scoring fixtures for natural supplementary input contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from paper2_alignment.natural_figure_inputs import load_mosta


def seal(folder: Path) -> None:
    """Create fixture byte identities independently of the production reader."""
    values = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.iterdir()
        if path.name != "sha256_manifest.json"
    }
    (folder / "sha256_manifest.json").write_text(json.dumps(values), encoding="utf-8")


@pytest.fixture
def mosta_fixture(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "runs/research/mosta_path_diagnostic_002"
    folder.mkdir(parents=True)
    config = {
        "endpoints_per_side": 3,
        "transport_mass": 0.75,
        "path_change_tolerance": 1e-9,
        "plan_objective_tie_tolerance": 1e-9,
    }
    (folder / "effective_config.json").write_text(json.dumps(config), encoding="utf-8")
    branch = {
        name: {"selected_start": 0, "starts": [{"loss": 0.1}, {"loss": 0.2}]}
        for name in ("ambient", "restricted", "euclidean")
    }
    (folder / "fit_diagnostics.json").write_text(
        json.dumps({"x": {"branches": branch}}), encoding="utf-8"
    )
    plan = np.repeat((np.eye(3) / 4)[None], 2, axis=0)
    metric = np.abs(np.arange(3)[:, None] - np.arange(3)[None])
    for axis in ("x", "y"):
        arrays = {}
        for name in branch:
            arrays[name + "_plans"] = plan
            arrays[name + "_source_distance"] = metric
            arrays[name + "_target_distance"] = metric
        np.savez_compressed(folder / (axis + "_predictions.npz"), **arrays)
        projection = {
            "source_reference": np.array(["A", "A", "B"]),
            "target_reference": np.array(["A", "B", "C"]),
            "source_xy": np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
            "target_xy": np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        }
        for direction in ("forward", "backward"):
            projection[direction + "_common_mask"] = np.array([True, True, False])
        projection.update(
            {
                "forward_ambient_predicted_labels": np.array(["A", "B", "A"]),
                "forward_euclidean_predicted_labels": np.array(["A", "A", "B"]),
                "backward_ambient_predicted_labels": np.array(["A", "B", "B"]),
                "backward_euclidean_predicted_labels": np.array(["A", "A", "B"]),
            }
        )
        np.savez_compressed(folder / (axis + "_annotation_projection.npz"), **projection)
    seal(folder)
    return tmp_path, folder


def test_counts_macro_recall_and_majority_use_the_same_common_sets(
    mosta_fixture: tuple[Path, Path]
) -> None:
    root, _ = mosta_fixture
    info, macro, _ = load_mosta(root)
    assert info["scores"][:, :, 3].tolist() == [[2, 1, 1], [1, 2, 2], [2, 1, 1], [1, 2, 2]]
    assert macro.tolist() == [
        [100.0, 50.0, 50.0],
        [50.0, 100.0, 100.0],
        [100.0, 50.0, 50.0],
        [50.0, 100.0, 100.0],
    ]
    assert info["path_changes"] == 0
    assert info["path_comparisons"] == 12


def test_changed_saved_projection_is_rejected_before_plotting(
    mosta_fixture: tuple[Path, Path]
) -> None:
    root, folder = mosta_fixture
    (folder / "x_annotation_projection.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="seal differs"):
        load_mosta(root)


def test_reference_cannot_choose_a_worse_own_objective_start(
    mosta_fixture: tuple[Path, Path]
) -> None:
    root, folder = mosta_fixture
    path = folder / "fit_diagnostics.json"
    data = json.loads(path.read_text("utf-8"))
    data["x"]["branches"]["ambient"]["selected_start"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")
    seal(folder)
    with pytest.raises(ValueError, match="own objective"):
        load_mosta(root)


def test_selected_mosta_run_must_stay_in_explicit_resource_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        load_mosta(tmp_path, "../outside")
