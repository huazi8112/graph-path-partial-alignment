"""Recompute S11's native common-box landmark exposure from full observed cell pools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from project_runtime import new_artifact_directory, prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

import numpy as np  # noqa: E402

from paper2_alignment.endpoint_figure_inputs import file_digest  # noqa: E402
from paper2_alignment.xenium_coverage_inputs import (  # noqa: E402
    distance_to_boundary,
    knn_graph,
    paired,
    side_rows,
)


def main() -> int:
    """Bind scientific inputs, trace nearby native anchors, and retain all three queries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.resource_root.resolve()
    intake = root / "runs/quality/xenium_serial_input_intake_001"
    paths = root / "runs/research/xenium_serial_path_exposure_001"
    controls = root / "runs/research/xenium_serial_external_validation_001"
    bound = {}
    for directory, names in [
        (
            intake,
            [
                "geometry_input/domain.json",
                "geometry_input/Rep1_native.npz",
                "geometry_input/Rep2_native.npz",
                "reference_quarantine/reference_xy_um.json",
            ],
        ),
        (
            paths,
            [
                "effective_config.json",
                "geometry_results.json",
                "Rep1_distances.npz",
                "Rep2_distances.npz",
            ],
        ),
        (controls, ["independent_structural_scores.json"]),
    ]:
        seal = json.loads((directory / "sha256_manifest.json").read_text(encoding="utf-8"))
        for name in names:
            path = directory / name
            actual = file_digest(path)
            if seal[name] != actual:
                raise ValueError("Scientific Xenium input seal failed: " + name)
            bound[path.relative_to(root).as_posix()] = actual
    config = json.loads((paths / "effective_config.json").read_text(encoding="utf-8"))
    domain = json.loads((intake / "geometry_input/domain.json").read_text(encoding="utf-8"))
    reference_path = intake / "reference_quarantine/reference_xy_um.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    geometry = json.loads((paths / "geometry_results.json").read_text(encoding="utf-8"))
    scores = json.loads(
        (controls / "independent_structural_scores.json").read_text(encoding="utf-8")
    )
    if (
        reference["pair_keys"] != [0, 1, 2]
        or reference["used_for_geometry_or_fit"] is not False
        or scores["reference_sha256"] != file_digest(reference_path)
    ):
        raise ValueError("Held-out landmark identities/provenance disagree.")
    sides, anchors = [], []
    for sample in ("Rep1", "Rep2"):
        with np.load(intake / f"geometry_input/{sample}_native.npz", allow_pickle=False) as stored:
            xy = stored["xy_um"]
        graph = knn_graph(xy, config["nn"])
        summary, nearby = side_rows(
            sample,
            "common_box",
            np.asarray(domain["rings"][sample]),
            xy,
            graph,
            np.asarray(reference["points"][sample]),
            config,
            distance_to_boundary,
            geometry["sections"][sample],
            paths / f"{sample}_distances.npz",
        )
        sides.extend(summary)
        anchors.extend(nearby)
    combined = paired(sides)
    if len(sides) != 6 or len(combined) != 3:
        raise ValueError(
            "Common-box exposure must retain all three registered queries on both sides."
        )
    summaries = []
    for direction in ("forward", "reverse"):
        strict = set(scores["strict_nearest_atom"][direction]["common_landmark_indices"])
        for name in ("nominal", "inset"):
            exposed = [row["pair_key"] for row in combined if row[name + "_both_sides_exposed"]]
            summaries.append(
                {
                    "domain": name,
                    "direction": direction,
                    "registered": 3,
                    "exposed": len(exposed),
                    "strict_common": len(strict.intersection(exposed)),
                    "strict_mean_error_um": None,
                }
            )
    if any(row["strict_common"] for row in summaries):
        raise ValueError(
            "This representative no-strict-coverage panel definition no longer applies."
        )
    run = new_artifact_directory(args.output_root.resolve(), "quality", "xenium_coverage_inputs")
    payload = {
        "geometry": geometry,
        "scores": scores,
        "exposed_summary": summaries,
        "native_common_box_sides": sides,
        "native_anchor_paths": anchors,
        "paired_common_box_coverage": combined,
        "input_sha256": bound,
        "scope": (
            "Full observed common-box pool; fixed three-query denominator; no new coupling fit"
        ),
    }
    (run / "coverage_inputs.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "run": str(run),
                "status": "PASS",
                "registered_queries": len(combined),
                "native_anchors_traced": len(anchors),
                "new_fits": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
