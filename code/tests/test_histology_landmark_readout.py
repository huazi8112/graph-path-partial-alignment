"""Analytic controls for native pixel binding and abstention-aware paired scoring."""

import numpy as np
import pytest

from paper2_alignment.histology_landmark_readout import bind_hires_centers, landmark_readout


def test_image_binding_joins_barcodes_and_swaps_fullres_axes() -> None:
    positions = {"A": (1, 4, 0, 40, 80), "B": (1, 2, 4, 10, 30)}
    lattice = np.array([[2, 4], [4, 0]])
    out = bind_hires_centers(["B", "A"], lattice, positions, 0.5, (61, 51))
    np.testing.assert_array_equal(out, [[15, 5], [40, 20]])
    with pytest.raises(ValueError, match="outside"):
        bind_hires_centers(["B", "A"], lattice, positions, 0.5, (31, 51))
    with pytest.raises(ValueError, match="indices"):
        bind_hires_centers(["A", "B"], lattice, positions, 0.5, (61, 51))


def test_common_denominator_and_geometry_precede_zero_row() -> None:
    source = np.array([[0.0, 0], [5.0, 0], [10.0, 0]])
    target = source + np.array([10.0, 0])
    cap = np.ones(3) / 3
    a = np.diag([1 / 3, 1 / 3, 0])
    b = np.diag([1 / 3, 0, 1 / 3])
    b[0, 0], b[0, 1] = 0, 1 / 3
    reference = np.array([[0.0, 0], [5.0, 0], [10.0, 0], [100.0, 0]])
    output = landmark_readout(
        source,
        target,
        cap,
        cap,
        {"a": a, "b": b},
        reference,
        reference + [10, 0],
        (100, 100),
        (1, 1),
        2 / 3,
    )
    forward = output["forward"]
    assert forward["common_landmark_indices"] == [0]
    assert output["reverse"]["common_landmark_indices"] == [1]
    assert forward["methods"]["b"]["common_mean_error"] == pytest.approx(0.05)
    assert forward["methods"]["b"]["all_landmark_loss"] == pytest.approx(2.05 / 4)
    assert [r["evaluation_status"] for r in forward["methods"]["a"]["rows"]] == [
        "covered",
        "covered",
        "zero_row",
        "geometry_miss",
    ]
