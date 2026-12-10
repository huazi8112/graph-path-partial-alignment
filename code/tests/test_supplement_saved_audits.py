"""Independent fixtures for supplemental geometry, reach and saved-solver accounting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from audit_endpoint_reach import nearest
from audit_native_spot_coverage import summarize_coverage
from audit_solver_records import _pot_stats, decode_exact, expand, pair_f1
from measure_br8100_footprint import nearest_pixel_map
from paper2_alignment.observed_pgw import hard_plans
from paper2_alignment.path_exposure_landmark_gate import exposure_coverage
from public_input_provenance import file_sha256
from score_br8100_image_domains import common_endpoint_metrics
from supplement_audit_io import SealedResources, new_output


def test_nonconsecutive_common_endpoints_against_exhaustive_paths() -> None:
    """Induced graph indexing must match a separately enumerated simple-path reference."""
    matrix = np.zeros((7, 7))
    edges = {(1, 3): 2, (3, 4): 2, (4, 6): 2, (1, 2): 1, (2, 6): 2, (1, 5): 1, (5, 6): 1}
    for (a, b), weight in edges.items():
        matrix[a, b] = matrix[b, a] = weight
    full, nominal, inner = (
        np.array([1, 2, 3, 4, 5, 6]),
        np.array([1, 2, 3, 4, 6]),
        np.array([1, 3, 4, 6]),
    )
    report, arrays = common_endpoint_metrics(
        csr_matrix(matrix),
        full,
        nominal,
        inner,
        np.arange(7) * 10,
        "fixture",
        {
            "finite_cohort_size": 4,
            "sampling_seed": 61116,
            "distance_change_tolerance": 1e-9,
            "shortest_path_source_block": 3,
        },
    )

    def shortest(left: int, right: int, allowed: set[int]) -> float:
        values = []

        def visit(node: int, used: set[int], cost: float) -> None:
            if node == right:
                values.append(cost)
            for choice in allowed - used:
                if matrix[node, choice]:
                    visit(choice, used | {choice}, cost + matrix[node, choice])

        visit(left, {left}, 0)
        return min(values, default=float("inf"))

    for name, allowed in (("permissive", full), ("nominal", nominal), ("inward_30px", inner)):
        expected = [
            [shortest(int(i), int(j), set(map(int, allowed))) for j in inner] for i in inner
        ]
        np.testing.assert_array_equal(arrays[f"cohort_{name}_pixels"], expected)
    np.testing.assert_array_equal(arrays["cohort_h5_rows"], inner * 10)
    assert report["paired"]["reachable_in_p"] == 6


def test_pixel_centers_and_exact_tie_owner() -> None:
    """Raster centers are integer [column,row]; equal distances retain the earlier atom."""
    atoms = np.array([[0.0, 1.0], [2.0, 1.0]])
    owners = nearest_pixel_map(atoms, width=4, height=3, radius=1)
    assert owners[1].tolist() == [0, 0, 1, 1]
    assert owners[0].tolist() == [0, -1, 1, -1]


def test_exposed_pair_endpoint_gate_keeps_fixed_reference_denominator() -> None:
    """Only endpoints incident to an actually lengthened pair expose nearby queries."""
    atoms = np.array([[0.0, 0], [2, 0], [8, 0]])
    full = np.array([[0.0, 2, 8], [2, 0, 6], [8, 6, 0]])
    restricted = full.copy()
    restricted[0, 1] = restricted[1, 0] = 3
    queries = np.array([[1.0, 0], [8, 0], [20, 0]])
    result = exposure_coverage(atoms, queries, full, restricted, 1, 1e-9)
    assert result["eligible_landmark_count"] == 3
    assert result["geometry_eligible_indices"] == [0, 1]
    assert result["exposed_geometry_eligible_indices"] == [0]
    assert result["changed_pair_count"] == 1 and result["exposed_endpoint_count"] == 2


def test_endpoint_exact_ties_prefer_lower_native_row() -> None:
    """The reach helper must preserve panel column order after native-row tie breaking."""
    xy = np.array([[0.0, 0], [1, 0], [2, 0]])
    columns, within = nearest(xy, np.array([2, 0]), radius=1)
    assert columns.tolist() == [1, 1, 0] and within.all()


def test_constructive_coverage_bound_and_guard() -> None:
    """Ninety-six disjoint one-pixel pairs independently attain the n+pair bound."""
    xy = np.column_stack((np.repeat(np.arange(96) * 10, 2) + np.tile([0, 1], 96), np.zeros(192)))
    report = summarize_coverage(xy, 1)
    assert report["disjoint_pairs"] == 96 and report["minimum_for_all"] == 96
    assert report["bound_at_192"] == 192
    bad = xy.copy()
    bad[:3, 0] = [0, 1, 2]
    with pytest.raises(ValueError, match="paired-component"):
        summarize_coverage(bad, 1)


def test_sealed_resources_tamper_traversal_and_no_overwrite(tmp_path: Path) -> None:
    """A matching shape or filename cannot replace a sealed artifact's byte identity."""
    run = tmp_path / "runs/quality/example_001"
    run.mkdir(parents=True)
    artifact = run / "input.json"
    artifact.write_text("{}", encoding="utf-8")
    (run / "sha256_manifest.json").write_text(
        json.dumps({"input.json": file_sha256(artifact)}), encoding="utf-8"
    )
    reader = SealedResources(tmp_path)
    assert reader.member("runs/quality/example_001", "input.json") == artifact
    artifact.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        reader.member("runs/quality/example_001", "input.json")
    with pytest.raises(ValueError, match="escapes"):
        reader.bind("../escape.json", "0" * 64)
    with pytest.raises(FileExistsError):
        new_output(run)


def test_actual_start_counts_caps_and_reuse() -> None:
    """Cap flags and traces count actual starts; identical-objective reuse counts no fit."""
    start: dict[str, Any] = {
        "iterations": 1,
        "objective_trace_native_units": [1, 0],
        "inner_lp_certificates": [{}],
        "outer_iteration_limit": 1000,
        "inner_emd_iteration_limit": 200000,
        "hit_iteration_cap": True,
    }
    record = {"status": "completed", "soft": {"starts": [start] * 3, "solver_called": True}}
    stats = _pot_stats(record, planned=True)
    assert stats["completed_starts"] == stats["outer_iterations_all_starts"] == 3
    assert stats["iteration_cap_hits"] == 3
    reused = _pot_stats({"status": "exact_duplicate", "reuses": "A"}, planned=True)
    assert reused["completed_starts"] == 0 and reused["identical_objective_reuse"]
    with pytest.raises(ValueError, match="Cyclic"):
        expand({"A": {"reuses": "B"}, "B": {"reuses": "A"}}, "A")


def test_exact_native_decode_retains_all_ties_and_zero_score() -> None:
    """Uniform soft weights tie all 5,400 feasible decodes; zero pair overlap is a score."""
    candidates = np.asarray(hard_plans(6, 6, 4), dtype=np.int64)
    tied = decode_exact(np.full((6, 6), 4 / 6**3), candidates)
    assert len(tied) == 5400
    reference = [[0, 0], [1, 1], [2, 2], [3, 3]]
    assert pair_f1(candidates, tied, reference) == 0.0
