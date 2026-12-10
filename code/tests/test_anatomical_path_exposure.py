"""Independent checks for native region admission and path-exposure counting."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.anatomical_path_exposure import COORDINATE_FRAME, admit_domains, exposure


def example_annotations() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return a fully synthetic reader packet with a rectangular domain and a hole."""
    frames = {
        sample: {
            "native_image_size_wh": [10, 10],
            "raw_image_sha256": sample * 64,
            "raw_image": f"test/{sample}.png",
        }
        for sample in ("a", "b")
    }
    manifest = [
        {
            "slice_id": sample,
            "native_png": f"{sample}.png",
            "width": 10,
            "height": 10,
            "image_sha256": value["raw_image_sha256"],
        }
        for sample, value in frames.items()
    ]
    rows = [
        {
            "slice_id": sample,
            "include_polygons": [
                {"structure": "synthetic tissue", "vertices": [[0, 0], [9, 0], [9, 9], [0, 9]]}
            ],
            "exclude_polygons": [
                {"structure": "synthetic hole", "vertices": [[2, 2], [4, 2], [4, 4], [2, 4]]}
            ],
        }
        for sample in frames
    ]
    return (
        {"coordinates": COORDINATE_FRAME, "annotator_code": "fixture", "path_domains": rows},
        manifest,
        frames,
    )


def fixture_graph() -> Any:
    """Build a known shortcut, detour, attached leaf, and baseline-disconnected vertex."""
    matrix = np.zeros((7, 7))
    for u, v, weight in [(0, 1, 1), (1, 2, 1), (0, 3, 2), (2, 3, 2), (3, 4, 1), (4, 5, 1)]:
        matrix[u, v] = matrix[v, u] = weight
    return csr_matrix(matrix)


def test_native_boundary_and_exclusion_precedence() -> None:
    annotation, manifest, frames = example_annotations()
    admitted = admit_domains(annotation, manifest, frames)
    points = np.array([[0, 0], [9, 9], [2, 2], [3, 3], [1, 5], [9.1, 5]], dtype=float)
    np.testing.assert_array_equal(
        admitted["a"].contains(points), [True, True, False, False, True, False]
    )


def test_reject_wrong_image_and_unfilled_template() -> None:
    annotation, manifest, frames = example_annotations()
    invalid = deepcopy(manifest)
    invalid[1]["image_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="sealed source"):
        admit_domains(annotation, invalid, frames)
    blank = deepcopy(annotation)
    blank["path_domains"][0]["include_polygons"] = []
    with pytest.raises(ValueError, match="no included anatomical area"):
        admit_domains(blank, manifest, frames)
    different_anatomy = deepcopy(annotation)
    different_anatomy["path_domains"][0]["include_polygons"][0]["structure"] = "different anatomy"
    with pytest.raises(ValueError, match="same names"):
        admit_domains(different_anatomy, manifest, frames)


def test_reject_non_simple_or_non_native_polygons() -> None:
    annotation, manifest, frames = example_annotations()
    for points, error in (
        ([[0, 0], [8, 8], [0, 6], [9, 0]], "self-intersect"),
        ([[0, 0], [10, 0], [0, 6]], "outside"),
    ):
        invalid = deepcopy(annotation)
        invalid["path_domains"][0]["include_polygons"][0]["vertices"] = points
        with pytest.raises(ValueError, match=error):
            admit_domains(invalid, manifest, frames)


def test_known_shortcut_and_both_kinds_of_disconnection() -> None:
    graph = fixture_graph()
    rows = np.arange(100, 107)
    allowed = np.isin(rows, [100, 102, 103, 105, 106])
    summary, table = exposure(graph, allowed, rows, 3, 48, "toy", 1e-9, 2)
    assert summary["unordered_pairs"] == 10
    assert summary["originally_reachable_pairs"] == 6
    assert summary["counts"] == {
        "initially_unreachable": 4,
        "newly_disconnected": 3,
        "finite_unchanged": 2,
        "finite_longer": 1,
    }
    assert summary["maximum_finite_ratio"] == 2
    assert summary["maximum_finite_lengthening_pixels"] == 2
    assert summary["largest_ratio_h5_rows"] == [100, 102]
    assert summary["cohort_longer_pairs"] == 1
    np.testing.assert_array_equal(table["cohort_h5_rows"], [100, 102, 103])
    np.testing.assert_array_equal(table["cohort_ambient_pixels"], [[0, 2, 2], [2, 0, 2], [2, 2, 0]])
    np.testing.assert_array_equal(
        table["cohort_restricted_pixels"], [[0, 4, 2], [4, 0, 2], [2, 2, 0]]
    )


def test_full_domain_and_too_small_cohort_preserve_denominator() -> None:
    graph = fixture_graph()
    rows = np.arange(7)
    summary, table = exposure(graph, np.ones(7, dtype=bool), rows, 7, 48, "toy", 1e-9, 3)
    assert summary["counts"] == {
        "initially_unreachable": 6,
        "newly_disconnected": 0,
        "finite_unchanged": 15,
        "finite_longer": 0,
    }
    assert summary["cohort_count"] == 6 and not summary["cohort_ready"]
    np.testing.assert_array_equal(table["cohort_ambient_pixels"], table["cohort_restricted_pixels"])
    empty, matrices = exposure(graph, np.zeros(7, dtype=bool), rows, 3, 48, "toy", 1e-9, 3)
    assert empty["unordered_pairs"] == 0 and not empty["cohort_ready"]
    assert not len(matrices["cohort_h5_rows"])


def test_permissive_layer_is_bound_to_images_and_allows_side_specific_names() -> None:
    annotation, manifest, frames = example_annotations()
    rows = annotation.pop("path_domains")
    rows[1]["include_polygons"][0]["structure"] = "permissive tissue on second section"
    annotation.update(
        annotation_layer="permissive_tissue",
        path_permissive_domains=rows,
        image_sha256={sample: frame["raw_image_sha256"] for sample, frame in frames.items()},
    )
    domains = admit_domains(annotation, manifest, frames, layer="permissive_tissue")
    assert set(domains) == set(frames)
    with pytest.raises(ValueError, match="candidate_shared_anatomy"):
        admit_domains(annotation, manifest, frames, layer="candidate_shared_anatomy")
    annotation["image_sha256"]["a"] = "0" * 64
    with pytest.raises(ValueError, match="sealed PNG hashes"):
        admit_domains(annotation, manifest, frames, layer="permissive_tissue")


def test_both_distances_use_fixed_edges_and_the_permissive_baseline() -> None:
    graph = fixture_graph()
    rows = np.arange(100, 107)
    shared = np.isin(rows, [100, 102, 103, 105, 106])
    permissive = rows != 101  # The inadmissible shortcut would shorten 100–102 to 2.
    report, table = exposure(graph, shared, rows, 3, 48, "toy", 1e-9, 2, permissive=permissive)
    assert report["observed_vertices"] == 7
    assert report["baseline_path_vertices"] == 6 and report["path_vertices"] == 5
    assert report["counts"] == {
        "initially_unreachable": 4,
        "newly_disconnected": 3,
        "finite_unchanged": 3,
        "finite_longer": 0,
    }
    np.testing.assert_array_equal(table["cohort_h5_rows"], [100, 102, 103])
    expected = [[0, 4, 2], [4, 0, 2], [2, 2, 0]]
    np.testing.assert_array_equal(table["cohort_ambient_pixels"], expected)
    np.testing.assert_array_equal(table["cohort_restricted_pixels"], expected)
    permissive[5] = False
    with pytest.raises(ValueError, match="1 spots outside"):
        exposure(graph, shared, rows, 3, 48, "toy", 1e-9, 2, permissive=permissive)
