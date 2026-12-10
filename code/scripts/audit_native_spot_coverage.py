"""Recompute the fixed-radius native-spot coverage envelope from public pixel frames."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from project_runtime import prepare_runtime, project_root
from public_input_provenance import provider_files
from supplement_audit_io import SealedResources, finish, new_output, read_json, write_csv

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial import cKDTree  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.transport_landmark_evaluation import _distances  # noqa: E402


def summarize_coverage(points: NDArray[np.float64], radius: float) -> dict[str, int | float]:
    """Certify coverage for native hires pixel coordinates of shape (n, 2).

    Both reportable centers and possible queries range over the same spot array.
    Raise ValueError if the frozen scorer does not induce singleton and pair
    components, or if the independent distance-based calculation disagrees.
    """
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 192:
        raise ValueError("Expected at least 192 distinct two-coordinate native spots.")
    if len(np.unique(points, axis=0)) != len(points) or not np.isfinite(points).all():
        raise ValueError("Native coordinates must be distinct and finite.")
    pitch = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
    if abs(pitch - radius) > 1e-9:
        raise ValueError("Saved radius differs from the independently reconstructed pitch.")
    inside = np.stack([_distances(points, spot) <= radius for spot in points])
    if not np.array_equal(inside, cdist(points, points) <= radius):
        raise ValueError("The two distance calculations disagree at the frozen radius.")
    degree_with_self = inside.sum(axis=1)
    if not np.array_equal(inside, inside.T) or not inside.diagonal().all():
        raise ValueError("Expected a symmetric, reflexive coverage relation.")
    if np.any(degree_with_self > 2):
        raise ValueError("The paired-component coverage formula does not apply.")
    pair_start, pair_end = np.nonzero(np.triu(inside, k=1))
    n = len(points)
    n_pairs = len(pair_start)
    n_single = n - 2 * n_pairs
    witness_order = np.concatenate((pair_start, np.flatnonzero(degree_with_self == 1), pair_end))
    observed = np.logical_or.accumulate(inside[witness_order], axis=0).sum(axis=1)
    panel_sizes = np.arange(1, n + 1)
    upper = np.minimum(n, np.minimum(2 * panel_sizes, panel_sizes + n_pairs))
    if not np.array_equal(observed, upper):
        raise ValueError("The constructive coverage witnesses do not attain the analytic bound.")
    return {
        "native_centers": n,
        "scoring_radius_hires_pixels": radius,
        "isolated_centers": n_single,
        "disjoint_pairs": n_pairs,
        "bound_at_192": int(upper[191]),
        "native_fraction_at_192": float(upper[191] / n),
        "minimum_for_50_percent": int(np.searchsorted(upper, (n + 1) // 2) + 1),
        "minimum_for_90_percent": int(np.searchsorted(upper, (9 * n + 9) // 10) + 1),
        "minimum_for_all": int(np.searchsorted(upper, n) + 1),
    }


def audit(resources: Path, providers: Path, frame_run: str, output: Path) -> None:
    """Verify native frames and image identities, then derive a constructive coverage bound."""
    inputs = SealedResources(resources)
    binding = read_json(inputs.member(frame_run, "frame_binding.json"))
    provider = provider_files(ROOT, providers, "dlpfc", [r["raw_image"] for r in binding])
    provider_hash = {r["path"]: r["sha256"] for r in provider}
    rows = []
    for section in binding:
        if provider_hash[section["raw_image"]] != section["raw_image_sha256"]:
            raise ValueError("Original provider image differs from native-frame binding.")
        inputs.hashes["provider:" + section["raw_image"]] = section["raw_image_sha256"]
        frame = inputs.member(frame_run, section["frame_artifact"])
        with np.load(frame, allow_pickle=False) as data:
            coordinates, ids = data["xy_hires"], data["h5_rows"]
            if len(ids) != section["eligible_rows"] or not np.all(np.diff(ids) > 0):
                raise ValueError("Native row identity, order or eligibility is inconsistent.")
            metrics = summarize_coverage(coordinates, section["nearest_native_pitch_median_pixels"])
        rows.append({"donor": section["donor"], "section": section["sample"], **metrics})
    if [r["section"] for r in rows] != ["151673", "151674", "151669", "151670"]:
        raise ValueError("Unexpected native sample identities or order.")
    output = new_output(output)
    write_csv(output / "native_spot_coverage.csv", rows)
    finish(output, inputs, Path(__file__), {"status": "PASS", "sections": len(rows)})


def main() -> int:
    """Read sealed public frames and export a new coverage table without selecting endpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--provider-root", type=Path, required=True)
    parser.add_argument("--frame-run", default="runs/quality/dlpfc_native_frame_001")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.resource_root, args.provider_root, args.frame_run, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
