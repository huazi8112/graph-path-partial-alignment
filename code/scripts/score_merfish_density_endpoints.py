"""Score every fixed density-registration endpoint after prediction freeze; no optimization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root


def score_endpoints(run: Path) -> list[dict[str, Any]]:
    """Recompute all eight endpoint errors using the original direct affine formula."""
    prepare_runtime(project_root())
    import numpy as np

    frozen = json.loads((run / "predictions_frozen.json").read_text("utf-8"))
    for name, expected in frozen.items():
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != expected:
            raise ValueError("A sealed density prediction changed before endpoint scoring.")
    inputs = [
        run / name
        for name in [
            "optimizer_results.csv",
            "per_annotation_errors.csv",
            "predictions.json",
            "input_bindings.json",
        ]
    ]
    pred = json.loads((run / "predictions.json").read_text(encoding="utf-8"))
    binding = json.loads((run / "input_bindings.json").read_text(encoding="utf-8"))
    cx = np.array(pred["similarity"]["source_centroid"])
    cy = np.array(pred["similarity"]["target_centroid"])
    diag = binding["target"]["native_frame_diagonal"]
    with (run / "per_annotation_errors.csv").open(encoding="utf-8", newline="") as f:
        primary = list(csv.DictReader(f))
    identity = sorted(
        [r for r in primary if r["model"] == "identity"], key=lambda r: int(r["annotation_index"])
    )
    assert len(identity) == 13 and [int(r["annotation_index"]) for r in identity] == list(range(13))
    x = np.array([[float(r["source_x"]), float(r["source_y"])] for r in identity])
    y = np.array([[float(r["target_x"]), float(r["target_y"])] for r in identity])
    original = np.array([float(r["error_stored_units"]) for r in identity])
    with (run / "optimizer_results.csv").open(encoding="utf-8", newline="") as f:
        endpoints = list(csv.DictReader(f))
    assert len(endpoints) == 8
    summaries = []
    per_point = []
    for r in endpoints:
        p = json.loads(r["parameters"])
        theta, s, tx, ty = p[:4]
        delta, h = p[4:] if len(p) == 6 else (0.0, 0.0)
        rotation = np.array(
            [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
        )
        a = (
            math.exp(s)
            * rotation
            @ np.array([[math.exp(delta), h], [0.0, math.exp(-delta)]])
            @ np.diag([int(r["parity"]), 1])
        )
        b = cy + diag * np.array([tx, ty]) - a @ cx
        errors = np.linalg.norm(x @ a.T + b - y, axis=1)
        for i, error in enumerate(errors):
            per_point.append(
                {
                    "model": r["model"],
                    "seed_index": r["seed_index"],
                    "parity": r["parity"],
                    "annotation_index": i,
                    "error_stored_units": float(error),
                    "error_target_diagonal": float(error / diag),
                }
            )
        summaries.append(
            {
                "model": r["model"],
                "seed_index": r["seed_index"],
                "parity": r["parity"],
                "image_loss": float(r["endpoint_loss"]),
                "optimizer_success": r["success"],
                "points_better_than_identity": int(np.sum(errors < original)),
                "mean_error_stored_units": float(errors.mean()),
                "median_error_stored_units": float(np.median(errors)),
                "max_error_stored_units": float(errors.max()),
                "mean_error_target_diagonal": float(errors.mean() / diag),
                "median_error_target_diagonal": float(np.median(errors) / diag),
                "max_error_target_diagonal": float(errors.max() / diag),
                "role": "posthoc endpoint attribution only; not a replacement method output",
            }
        )
    for name, rows in [
        ("posthoc_endpoint_summary.csv", summaries),
        ("posthoc_endpoint_errors.csv", per_point),
    ]:
        with (run / name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (run / "posthoc_endpoint_analysis_binding.json").open("x", encoding="utf-8") as f:
        json.dump(
            {
                "analysis": "posthoc saved endpoints only, no optimization",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                "all_endpoints": 8,
                "all_endpoint_point_errors": 104,
                "primary_predictions_replaced": False,
            },
            f,
            indent=2,
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"scored_endpoints": len(score_endpoints(args.run_directory.resolve()))}))


if __name__ == "__main__":
    main()
