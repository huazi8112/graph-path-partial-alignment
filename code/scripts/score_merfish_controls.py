"""Independently rescore MERFISH saved-plan controls before aggregation sensitivity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, TypeAlias

from project_runtime import prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
HERE = ROOT / "runs/quality/paper2_existing_experiment_audit_001"


def read_json(path: Path) -> Any:
    """Read local UTF-8 JSON without executing source files."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read saved full-precision table fields."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path: Path) -> str:
    """Hash a file that remains inside the selected project."""
    assert path.resolve().is_relative_to(ROOT)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def queries(
    source: Array,
    target: Array,
    plan: Array,
    source_points: Array,
    target_points: Array,
    diagonal: float,
) -> tuple[Array, NDArray[np.bool_], NDArray[np.int64]]:
    """Recompute nearest-atom conditional predictions at each structural point."""
    nearest = np.argmin(((source_points[:, None] - source[None]) ** 2).sum(2), axis=1)
    masses = plan.sum(1)[nearest]
    covered = masses > 1e-12
    errors = np.full(len(nearest), np.nan)
    predictions = (plan[nearest[covered]] @ target) / masses[covered, None]
    errors[covered] = np.linalg.norm(predictions - target_points[covered], axis=1) / diagonal
    return errors, covered, nearest


def merfish() -> dict[str, Any]:
    """Verify both natural 300-atom catalogs, scores and common scoring sets."""
    reference_run = ROOT / "runs/research/merfish_image_registration_001"
    reference_path = reference_run / "per_annotation_errors.csv"
    refs = sorted(
        (row for row in read_csv(reference_path) if row["model"] == "identity"),
        key=lambda row: int(row["annotation_index"]),
    )
    assert [int(row["annotation_index"]) for row in refs] == list(range(13))
    source_points = np.array([[float(r["source_x"]), float(r["source_y"])] for r in refs])
    target_points = np.array([[float(r["target_x"]), float(r["target_y"])] for r in refs])
    frames = read_json(reference_run / "input_bindings.json")
    diagonal_forward = frames["target"]["native_frame_diagonal"]
    diagonal_reverse = frames["source"]["native_frame_diagonal"]
    verified, selected = [], []
    checked_files = 0
    max_error = 0.0
    objective_error = 0.0
    for run_name in ("merfish_complete_baselines_001", "merfish_native_paste2_001"):
        run = ROOT / "runs/research" / run_name
        frozen = read_json(run / "plans_frozen.json")
        for name, expected in frozen.items():
            assert digest(run / name) == expected, (run_name, name)
            checked_files += 1
        evaluation_binding = read_json(run / "evaluation_bindings.json")
        assert evaluation_binding["sha256"] == digest(reference_path)
        with np.load(run / "inputs/common_inputs.npz", allow_pickle=False) as raw:
            inputs = {key: raw[key].copy() for key in raw.files}
        sx, ty, a, b = (inputs[k] for k in ("source_coordinates", "target_coordinates", "a", "b"))
        assert sx.shape == ty.shape == (300, 2) and len(inputs["gene_ids"]) == 483
        saved_summary = {row["plan_id"]: row for row in read_csv(run / "landmark_summary.csv")}
        saved_points = {
            (row["plan_id"], int(row["reference_index"])): row
            for row in read_csv(run / "per_landmark_results.csv")
        }
        cache = {}
        for item in read_json(run / "plan_catalog.json"):
            path = run / item["path"]
            if path not in cache:
                with np.load(path, allow_pickle=False) as raw:
                    cache[path] = {key: raw[key].copy() for key in raw.files}
            plan = cache[path][item["key"]]
            mass = 0.75 if item["track"] == "supplied_075" else 1.0
            violation = max(
                abs(float(plan.sum()) - mass),
                float((plan.sum(1) - a).max()),
                float((plan.sum(0) - b).max()),
                float(-plan.min()),
            )
            assert np.isfinite(plan).all() and violation < 1e-8
            errors, covered, nearest = queries(
                sx, ty, plan, source_points, target_points, diagonal_forward
            )
            saved = saved_summary[item["plan_id"]]
            assert int(covered.sum()) == int(saved["covered_reference_count"])
            mean = float(errors[covered].mean())
            loss = float(np.where(covered, errors, 1).mean())
            for observed, field in (
                (mean, "covered_mean_error_target_diagonal"),
                (loss, "all_reference_mean_unit_abstention_loss"),
            ):
                error = abs(observed - float(saved[field]))
                assert error < 1e-11, (item["plan_id"], field, error)
                max_error = max(max_error, error)
            for j in range(13):
                saved_point = saved_points[item["plan_id"], j]
                assert int(nearest[j]) == int(saved_point["source_atom_index"])
                assert bool(covered[j]) == (saved_point["covered"] == "True")
                if covered[j]:
                    error = abs(float(errors[j]) - float(saved_point["error_target_diagonal"]))
                    assert error < 1e-11
                    max_error = max(max_error, error)
            verified.append(
                {
                    "run": run_name,
                    "plan_id": item["plan_id"],
                    "kind": item["kind"],
                    "maximum_feasibility_violation": violation,
                }
            )
            if item["kind"] != "selected":
                continue
            reverse_errors, reverse_covered, _ = queries(
                ty, sx, plan.T, target_points, source_points, diagonal_reverse
            )
            selected.append(
                {
                    "run": run_name,
                    "track": item["track"],
                    "method": item["method"],
                    "covered_forward": int(covered.sum()),
                    "covered_reverse": int(reverse_covered.sum()),
                    "original_forward_mean": mean,
                    "original_all13_penalty_loss": loss,
                    "reverse_covered_mean": float(reverse_errors[reverse_covered].mean()),
                    "forward_errors": [float(x) if np.isfinite(x) else None for x in errors],
                    "reverse_errors": [
                        float(x) if np.isfinite(x) else None for x in reverse_errors
                    ],
                }
            )
            if run_name == "merfish_complete_baselines_001":
                result = read_json(run / "cases" / item["case_id"] / "result.json")
                dx, dy, e = (inputs[k] for k in ("dx", "dy", "expression"))
                r, c = plan.sum(1), plan.sum(0)
                geometry = (
                    float(
                        r @ (dx * dx) @ r + c @ (dy * dy) @ c - 2 * np.sum((dx @ plan @ dy) * plan)
                    )
                    / mass**2
                )
                expression = float(np.sum(e * plan)) / mass
                alpha = float(read_json(run / "cases" / item["case_id"] / "result.json")["alpha"])
                objective = (1 - alpha) * expression + alpha * geometry
                error = abs(objective - float(result["objective"]))
                assert error < 1e-10, (item["case_id"], error)
                objective_error = max(objective_error, error)
    common_sets = {}
    for track in ("supplied_100", "supplied_075"):
        members = [row for row in selected if row["track"] == track]
        forward_ids = [
            j for j in range(13) if all(row["forward_errors"][j] is not None for row in members)
        ]
        paired_ids = [
            j for j in forward_ids if all(row["reverse_errors"][j] is not None for row in members)
        ]
        common_sets[track] = {
            "forward_reference_indices": forward_ids,
            "bidirectional_reference_indices": paired_ids,
        }
        for row in members:
            row["common_forward_count"] = len(forward_ids)
            row["common_forward_mean"] = float(
                np.mean([row["forward_errors"][j] for j in forward_ids])
            )
            row["common_bidirectional_count"] = len(paired_ids)
            row["common_bidirectional_mean"] = float(
                np.mean(
                    [
                        row[direction + "_errors"][j]
                        for direction in ("forward", "reverse")
                        for j in paired_ids
                    ]
                )
            )
    baseline = ROOT / "runs/research/merfish_complete_baselines_001/inputs"
    native = ROOT / "runs/research/merfish_native_paste2_001/inputs"
    shared = {}
    for name in ("source_atoms.npz", "target_atoms.npz", "source_counts.npz", "target_counts.npz"):
        with (
            np.load(baseline / name, allow_pickle=False) as left,
            np.load(native / name, allow_pickle=False) as right,
        ):
            equal = left.files == right.files and all(
                np.array_equal(left[key], right[key]) for key in left.files
            )
            assert equal, name
            shared[name] = "array-identical"
    with (
        np.load(baseline / "common_inputs.npz", allow_pickle=False) as left,
        np.load(native / "common_inputs.npz", allow_pickle=False) as right,
    ):
        for key in ("source_coordinates", "target_coordinates", "a", "b", "gene_ids"):
            assert np.array_equal(left[key], right[key]), key
        for key in ("dx", "dy"):
            expected = left[key] / left[key].max() * right["expression"].max()
            np.testing.assert_allclose(right[key], expected, atol=1e-11, rtol=1e-12)
        shared["common_inputs.npz"] = (
            "Coordinates, capacities and genes identical. Native GLM-PCA expression "
            "and official D/max(D)*max(M) spatial normalization differ as preregistered."
        )
    for track in ("supplied_100", "supplied_075"):
        with (
            np.load(
                baseline.parent / "initializations" / f"{track}.npz", allow_pickle=False
            ) as left,
            np.load(
                native.parent / "initializations" / f"{track}.npz", allow_pickle=False
            ) as right,
        ):
            for key in ("product", "geometry_positive", "geometry_negative", "random_ot"):
                assert np.array_equal(left[key], right[key]), (track, key)
    result = {
        "status": "PASS",
        "selected_cases": len(selected),
        "evaluated_saved_records": len(verified),
        "forward_point_scores_checked": len(verified) * 13,
        "frozen_file_hashes_verified": checked_files,
        "maximum_landmark_score_difference": max_error,
        "maximum_common_objective_difference": objective_error,
        "same_input_native_model": shared,
        "reference_scope": (
            "13 external but repeatedly observed development structural points, one natural pair"
        ),
        "reverse_scope": (
            "New retrospective scoring of saved plans; not an independent held-out experiment"
        ),
        "reverse_frame_diagonal": diagonal_reverse,
        "forward_frame_diagonal": diagonal_forward,
        "physical_unit": "unverified, not micrometres",
        "common_sets": common_sets,
        "selected": selected,
        "checked_records": verified,
    }
    with (HERE / "merfish_recomputed.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    fields = [key for key in selected[0] if not key.endswith("_errors")]
    with (HERE / "merfish_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in selected)
    return {
        key: value for key, value in result.items() if key not in ("selected", "checked_records")
    }


def main() -> None:
    """Verify the frozen common/native plans; no fitting or selection by references."""
    global HERE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    HERE = parser.parse_args().output.resolve()
    if not HERE.is_relative_to(ROOT / "runs/quality") or not HERE.is_dir():
        raise ValueError("Initialize an unused project quality output first.")
    merfish()


if __name__ == "__main__":
    main()
