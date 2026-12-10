"""Recompute native spot reach and plan availability from sealed DLPFC endpoint fits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root
from supplement_audit_io import SealedResources, finish, new_output, read_json, write_csv

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

from audit_native_spot_coverage import summarize_coverage  # noqa: E402

MASS_THRESHOLD = 1e-12


def nearest(
    xy: NDArray[np.float64], indices: NDArray[np.int64], radius: float
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Return nearest panel columns and fixed-radius flags for all native locations.

    xy is (native count, 2) in hires pixels in increasing H5 row order.
    indices indexes xy in panel order. Exact distance ties prefer the lowest H5 row.
    """
    order = np.argsort(indices)
    panel = xy[indices[order]]
    delta = xy[:, None, :] - panel[None, :, :]
    distances = np.hypot(delta[..., 0], delta[..., 1])
    columns = np.argmin(distances, axis=1)
    within = distances[np.arange(len(xy)), columns] <= radius
    if not np.array_equal(within, (cdist(xy, panel).min(axis=1) <= radius)):
        raise ValueError(
            "Centres disagree at the frozen radius under an independent distance check."
        )
    return order[columns], within


def audit_rows(
    resources: Path,
    frame_run: str,
    phase_run: str,
    endpoint_run: str,
) -> tuple[list[dict[str, Any]], SealedResources]:
    """Derive coverage from coordinates and choose saved starts by their own loss only.

    No archived coverage or score summary is read. The per-section upper bound is
    reconstructed using the exact radius and native coordinates; no fits run.
    """
    inputs = SealedResources(resources)
    binding = {
        row["sample"]: row for row in read_json(inputs.member(frame_run, "frame_binding.json"))
    }
    config = read_json(inputs.member(endpoint_run, "config.json", "input_seal.json"))
    arms = config["arms"]
    cases = [f"{sample}_{n}" for sample, row in config["sections"].items() for n in row["sizes"]]
    ceilings: dict[str, Any] = {}
    records = []
    for case in cases:
        section, size = case.split("_")
        n = int(size)
        frame_record = binding[section]
        frame = inputs.member(frame_run, frame_record["frame_artifact"])
        coords = inputs.member(phase_run, f"coordinate_inputs/{section}.npz", "SHA256_manifest.txt")
        with (
            np.load(frame, allow_pickle=False) as source,
            np.load(coords, allow_pickle=False) as grid,
        ):
            xy, ids = source["xy_hires"], source["h5_rows"]
            assert np.array_equal(ids, grid["h5_rows"]) and np.all(np.diff(ids) > 0)
            assert np.array_equal(source["array_row_col"], grid["array_row_col"])
            assert np.array_equal(source["h5_id"], grid["observation_ids"])
        radius = float(frame_record["nearest_native_pitch_median_pixels"])
        if section not in ceilings:
            ceilings[section] = summarize_coverage(xy, radius)
        reference = inputs.member(endpoint_run, f"reference/{case}.npz", "reference_seal.json")
        with np.load(reference, allow_pickle=False) as views:
            left, right = views["source_rows"], views["target_rows"]
            exposed = views["source_incident"]
        assert len(np.unique(left)) == len(np.unique(right)) == n
        ls, left_reach = nearest(xy, left, radius)
        rs, right_reach = nearest(xy, right, radius)
        left_all, right_all = left_reach.copy(), right_reach.copy()
        counts: dict[str, int] = {}
        for arm in arms:
            directory = f"predictions/{case}_{arm.replace('/', '')}"
            status = read_json(
                inputs.member(endpoint_run, directory + "/status.json", "prediction_seal.json")
            )
            if status["status"] != "complete":
                raise ValueError("An endpoint method has no completed saved output.")
            scores = status["starts"]
            winner = min(range(len(scores)), key=lambda i: (scores[i]["loss"], i))
            path = inputs.member(endpoint_run, directory + "/plans.npz", "prediction_seal.json")
            with np.load(path, allow_pickle=False) as stored:
                plan = stored["plans"][winner]
            assert plan.shape == (n, n) and np.isfinite(plan).all()
            pred_left = left_reach & (plan.sum(axis=1)[ls] > MASS_THRESHOLD)
            pred_right = right_reach & (plan.sum(axis=0)[rs] > MASS_THRESHOLD)
            arm_tag = arm.replace("/", "").lower()
            counts[f"{arm_tag}_source_predictable"] = int(pred_left.sum())
            counts[f"{arm_tag}_target_predictable"] = int(pred_right.sum())
            left_all &= pred_left
            right_all &= pred_right
        upper = min(len(xy), 2 * n, n + int(ceilings[section]["disjoint_pairs"]))
        assert max(left_reach.sum(), right_reach.sum()) <= upper
        both = left_reach & right_reach
        both_all = left_all & right_all
        records.append(
            {
                "donor": frame_record["donor"],
                "section": section,
                "endpoints_per_view": n,
                "native_centres": len(xy),
                "radius_hires_pixels": radius,
                "single_view_upper": upper,
                "source_reachable": int(left_reach.sum()),
                "target_reachable": int(right_reach.sum()),
                "both_reachable": int(both.sum()),
                "both_all_arms_predictable": int(both_all.sum()),
                "both_reachable_source_exposed": int((both & exposed[ls]).sum()),
                "both_all_arms_predictable_source_exposed": int((both_all & exposed[ls]).sum()),
                **counts,
            }
        )
    if len(records) != len(cases) or len(cases) != 10:
        raise ValueError("Expected all ten frozen endpoint panels.")
    return records, inputs


def main() -> int:
    """Export all ten saved-panel reach records to an unused explicit directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--frame-run", default="runs/quality/dlpfc_native_frame_001")
    parser.add_argument("--phase-run", default="runs/quality/bioinformatics_phase1_001")
    parser.add_argument("--endpoint-run", default="runs/research/dlpfc_endpoint_scale_002")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, inputs = audit_rows(args.resource_root, args.frame_run, args.phase_run, args.endpoint_run)
    output = new_output(args.output)
    write_csv(output / "coverage_by_panel.csv", rows)
    finish(output, inputs, Path(__file__), {"status": "PASS", "panels": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
