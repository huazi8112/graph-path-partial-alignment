"""Check exploratory geometry panels, source seals, denominators and nested distances."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root
from public_input_provenance import checked_path, file_sha256
from supplement_audit_io import SealedResources, finish, new_output, read_json, save_json, write_csv

ROOT = project_root()
prepare_runtime(ROOT)

import numpy as np  # noqa: E402


def verify(resources: Path, run: str, output: Path) -> list[dict[str, Any]]:
    """Validate a newly sealed geometry result; write an independently checked table."""
    inputs = SealedResources(resources)
    receipt = read_json(inputs.member(run, "frozen_inputs.json"))
    for name, expected in receipt["input_hashes"].items():
        inputs.bind(run + "/inputs/" + name, expected)
    for name, expected in receipt["current_geometry_sources"].items():
        if file_sha256(checked_path(ROOT, name)) != expected:
            raise ValueError("Current geometry source changed after input freezing.")
    snapshot = inputs.member(run, "source_snapshot.py")
    if file_sha256(snapshot) != file_sha256(ROOT / "code/scripts/score_br8100_image_domains.py"):
        raise ValueError("Frozen geometry producer differs from the current producer.")
    status = read_json(inputs.member(run, "status.json"))
    if status["eligible_for_formal_anatomical_comparison"] or status["optimization_performed"]:
        raise ValueError("Exploratory geometry cannot assert formal validation or optimization.")
    config = read_json(inputs.member(run, "inputs/effective_config.json"))
    results = read_json(inputs.member(run, "geometry_results.json"))
    rows: list[dict[str, Any]] = []
    panels: dict[str, Any] = {}
    for sample, result in results.items():
        nominal = result["all_nominal_endpoints"]
        paired = result["paired_boundary_sensitivity"]
        counts = result["vertex_counts"]
        assert counts["permissive"] >= counts["nominal"] >= counts["inward_30px"]
        assert nominal["unordered_pairs"] == counts["nominal"] * (counts["nominal"] - 1) // 2
        assert paired["unordered_pairs"] == counts["inward_30px"] * (counts["inward_30px"] - 1) // 2
        assert sum(nominal["counts"].values()) == nominal["unordered_pairs"]
        with np.load(inputs.member(run, sample + "_geometry.npz"), allow_pickle=False) as data:
            h5, common = data["cohort_h5_rows"], data["common_endpoint_h5_rows"]
            assert len(common) == counts["inward_30px"]
            assert len(h5) == config["finite_cohort_size"]
            assert np.all(np.diff(common) > 0) and np.all(np.diff(h5) > 0)
            assert np.all(np.isin(h5, common))
            tri = np.triu_indices(len(h5), 1)
            matrices = [
                data[f"cohort_{name}_pixels"] for name in ("permissive", "nominal", "inward_30px")
            ]
            for distances in matrices:
                assert distances.shape == (len(h5), len(h5)) and np.isfinite(distances).all()
                assert np.allclose(distances, distances.T, rtol=1e-12, atol=1e-12)
                assert np.all(np.diag(distances) == 0) and np.min(distances[tri]) > 0
            eps = paired["distance_change_tolerance_pixels"]
            assert np.allclose(np.median(matrices[0][tri]), paired["ambient_panel_scale_pixels"])
            assert all(np.all(matrices[i][tri] + eps >= matrices[i - 1][tri]) for i in (1, 2))
            panels[sample] = {
                "common_panel_pairs": len(tri[0]),
                "nominal_longer": int(np.sum((matrices[1] - matrices[0])[tri] > eps)),
                "inward_longer": int(np.sum((matrices[2] - matrices[0])[tri] > eps)),
            }
        for label, metric in (
            ("all_nominal_endpoints", nominal),
            ("fixed_common_nominal", paired["nominal"]),
            ("fixed_common_inward_30px", paired["inward_30px"]),
        ):
            values = metric["counts"]
            denominator = (
                nominal["originally_reachable_pairs"]
                if label == "all_nominal_endpoints"
                else paired["paired"]["reachable_in_p"]
            )
            assert sum(v for k, v in values.items() if k != "initially_unreachable") == denominator
            rows.append(
                {
                    "section": sample,
                    "comparison": label,
                    "reachable_in_p": denominator,
                    "longer": values["finite_longer"],
                    "percent_longer": 100 * values["finite_longer"] / denominator,
                    "newly_disconnected": values["newly_disconnected"],
                }
            )
        assert (
            paired["nominal"]["counts"]["finite_longer"]
            == paired["paired"]["finite_longer_in_both"]
        )
        assert paired["inward_30px"]["counts"]["finite_longer"] == (
            paired["paired"]["finite_longer_in_both"]
            + paired["paired"]["changed_only_in_inward_domain"]
        )
    output = new_output(output)
    write_csv(output / "summary.csv", rows)
    save_json(
        output / "verification.json",
        {
            "status": "PASS",
            "frozen_input_and_current_source_hashes": True,
            "denominator_reconstructed_from_canonical_h5_indices": True,
            "matrix_symmetry_diagonal_and_subset_monotonicity": True,
            "stored_panel": panels,
        },
    )
    finish(output, inputs, Path(__file__), {"status": "PASS", "rows": len(rows)})
    return rows


def main() -> int:
    """Verify explicit saved results and write a new table without refitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--geometry-run", default="runs/research/br8100_model_geometry_001")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.resource_root, args.geometry_run, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
