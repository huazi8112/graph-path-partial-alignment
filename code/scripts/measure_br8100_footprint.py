"""Recompute native-pixel and native-spot reach of fixed exploratory path changes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TypeAlias, cast

from project_runtime import prepare_runtime, project_root
from supplement_audit_io import SealedResources, finish, new_output, read_json, write_csv

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.anatomical_path_exposure import admit_domains  # noqa: E402
from paper2_alignment.path_exposure_landmark_gate import exposure_coverage  # noqa: E402

Float: TypeAlias = NDArray[np.float64]
Int: TypeAlias = NDArray[np.int64]


def nearest_pixel_map(atoms: Float, width: int, height: int, radius: float) -> Int:
    """Index of the closest atom within one pitch at each integer image pixel, or -1."""
    owner = np.full((height, width), -1, dtype=np.int64)
    best = np.full((height, width), np.inf)
    for i, (x, y) in enumerate(atoms):
        x0, x1 = max(0, int(np.ceil(x - radius))), min(width, int(np.floor(x + radius)) + 1)
        y0, y1 = max(0, int(np.ceil(y - radius))), min(height, int(np.floor(y + radius)) + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        distance = np.hypot(xx - x, yy - y)
        local_best = best[y0:y1, x0:x1]
        take = (distance <= radius) & (distance < local_best)
        local_best[take] = distance[take]
        owner[y0:y1, x0:x1][take] = i
    return owner


def measure(resources: Path, geometry_run: str, frame_run: str, output: Path) -> None:
    """Rasterize integer pixel centers and compare independently to the fixed readout."""
    inputs = SealedResources(resources)
    frames = {
        row["sample"]: row
        for row in read_json(inputs.member(frame_run, "frame_binding.json"))
        if row["donor"] == "Br8100"
    }
    domains = admit_domains(
        read_json(inputs.member(geometry_run, "inputs/inward_30px.json")),
        read_json(inputs.member(geometry_run, "inputs/image_manifest.json")),
        frames,
        layer="candidate_shared_anatomy",
    )
    summary = []
    for sample, frame in frames.items():
        radius = frame["nearest_native_pitch_median_pixels"]
        width, height = frame["native_image_size_wh"]
        with (
            np.load(inputs.member(frame_run, frame["frame_artifact"]), allow_pickle=False) as f,
            np.load(inputs.member(geometry_run, f"{sample}_geometry.npz"), allow_pickle=False) as g,
        ):
            rows, xy = f["h5_rows"], f["xy_hires"]
            idx = cast(Int, np.searchsorted(rows, g["cohort_h5_rows"]))
            assert len(idx) == 192 and np.array_equal(rows[idx], g["cohort_h5_rows"])
            atoms = xy[idx]
            mask = domains[sample].contains(xy)
            assert np.array_equal(rows[mask], g["common_endpoint_h5_rows"])
            owners = nearest_pixel_map(atoms, width, height, radius)
            tissue = np.zeros(owners.shape, dtype=bool)
            for start in range(0, height, 32):
                yy, xx = np.mgrid[start : min(height, start + 32), :width]
                tissue[start : start + len(yy)] = (
                    domains[sample]
                    .contains(np.column_stack((xx.ravel(), yy.ravel())).astype(float))
                    .reshape(xx.shape)
                )
            owner_tissue = owners[tissue]
            reachable = owner_tissue[owner_tissue >= 0]
            distances = read_json(inputs.member(geometry_run, "geometry_results.json"))[sample][
                "paired_boundary_sensitivity"
            ]
            for branch in ["nominal", "inward_30px"]:
                full, restricted = g["cohort_permissive_pixels"], g[f"cohort_{branch}_pixels"]
                tol = distances["distance_change_tolerance_pixels"]
                spot = exposure_coverage(atoms, xy[mask], full, restricted, radius, tol)
                upper = np.triu(restricted - full > tol, 1)
                affected = upper.any(0) | upper.any(1)
                assert int(affected.sum()) == spot["exposed_endpoint_count"]
                # Cross-check the pixel raster with the project scoring function on a fixed grid.
                sy, sx = np.nonzero(tissue[::19, ::19])
                probes = np.column_stack((19 * sx, 19 * sy)).astype(float)
                check = exposure_coverage(atoms, probes, full, restricted, radius, tol)
                own = owners[19 * sy, 19 * sx]
                assert np.array_equal(np.flatnonzero(own >= 0), check["geometry_eligible_indices"])
                assert np.array_equal(
                    np.flatnonzero((own >= 0) & affected[own]),
                    check["exposed_geometry_eligible_indices"],
                )
                for unit, total, covered, exposed in [
                    (
                        "pixel_center",
                        len(owner_tissue),
                        len(reachable),
                        int(affected[reachable].sum()),
                    ),
                    (
                        "native_spot_center",
                        int(mask.sum()),
                        len(spot["geometry_eligible_indices"]),
                        len(spot["exposed_geometry_eligible_indices"]),
                    ),
                ]:
                    summary.append(
                        dict(
                            section=sample,
                            boundary=branch,
                            unit=unit,
                            denominator=total,
                            local_coverage=covered,
                            exposed_local_coverage=exposed,
                            exposed_panel_atoms=int(affected.sum()),
                            changed_panel_pairs=int(upper.sum()),
                        )
                    )
    output = new_output(output)
    write_csv(output / "footprint.csv", summary)
    finish(output, inputs, Path(__file__), {"status": "PASS", "rows": len(summary)})


def main() -> int:
    """Write a new footprint table; do not read labels, expression, fitted plans or old tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--geometry-run", default="runs/research/br8100_model_geometry_001")
    parser.add_argument("--frame-run", default="runs/quality/dlpfc_native_frame_001")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.resource_root, args.geometry_run, args.frame_run, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
