"""Native-frame extent fixtures, independent of the actual public annotations."""

import numpy as np
import pytest

from admit_merfish_expression import frame_compatibility


def test_extended_pixel_frame_preserves_original_coordinates() -> None:
    xy = np.array([[-7.5, 0.0], [30.0, 22.5]])
    original = xy.copy()
    r = frame_compatibility(xy, np.array([0.0, 15.0, 30.0]), np.array([0.0, 15.0]))
    assert r["all_inside_frame"] and r["frame_extents_xy"] == [[-7.5, 37.5], [-7.5, 22.5]]
    np.testing.assert_array_equal(xy, original)
    assert not r["semantic_landmark_correspondence_proven"]


def test_outside_cells_warn_without_clipping_or_deletion() -> None:
    xy = np.array([[-8.0, 0.0], [0.0, 0.0]])
    r = frame_compatibility(xy, np.array([0.0, 15.0]), np.array([0.0, 15.0]))
    assert r["cells_outside_frame"] == 1 and r["cells_inside_frame"] == 1
    assert not r["all_inside_frame"] and xy[0, 0] == -8


def test_invalid_frame_and_coordinate_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        frame_compatibility(np.array([[np.nan, 0.0]]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        frame_compatibility(np.array([[0.0, 0.0]]), np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0]))
