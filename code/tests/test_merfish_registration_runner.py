"""Small synthetic fixtures; never access the public MERFISH evaluation coordinates."""

from typing import Any

import numpy as np

from paper2_alignment.density_registration import DensityRaster
from run_merfish_image_registration import (
    coverage,
    frame_diagonal,
    initial_parameters,
    score_annotations,
)


def test_native_center_extended_diagonal() -> None:
    assert frame_diagonal(np.array([10.0, 13.0, 16.0]), np.array([20.0, 24.0])) == np.hypot(9, 8)


def test_initializations_complete_deterministic_and_no_annotation_arguments() -> None:
    config = {
        "parities": [1, -1],
        "rotation_initializations": 24,
        "relative_initial_scales": [0.8, 1.0, 1.25],
    }
    starts = initial_parameters(2.0, config)
    assert len(starts) == 144
    assert sum(p == 1 for p, _ in starts) == 72
    assert len({(p, *x.tolist()) for p, x in starts}) == 144
    assert all(np.array_equal(x[2:], [0.0, 0.0]) for _, x in starts)
    assert starts[0][1][0] == -np.pi
    assert max(x[0] for _, x in starts) < np.pi


def test_annotation_metrics_have_exact_original_coordinate_identity() -> None:
    x = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    y = x + np.array([1.0, 2.0])
    predictions: dict[str, dict[str, Any]] = {
        "identity": {"A": np.eye(2).tolist(), "b": [0.0, 0.0], "image_loss": 0.5},
        "fixture": {"A": np.eye(2).tolist(), "b": [1.0, 2.0], "image_loss": 0.0},
    }
    rows, summary = score_annotations(predictions, x, y, 10.0)
    assert len(rows) == 6
    assert summary[0]["median_error_stored_units"] == np.sqrt(5)
    assert summary[1]["max_error_target_diagonal"] == 0
    assert summary[1]["points_better_than_identity"] == 3


def test_grid_coverage_is_diagnostic_and_keeps_both_directions() -> None:
    raster = DensityRaster(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]), np.ones((2, 3)))
    v = coverage(np.eye(2), np.array([1.0, 0.0]), raster, raster)
    assert v["source_grid_inside_fraction"] == v["target_grid_inside_fraction"] == 2 / 3
    assert v["source_density_weighted_inside_fraction"] == 2 / 3
