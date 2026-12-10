"""Verify the sealed plans and explain the one paired ROI landmark's coverage loss."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402
from frozen_runtime import source_file as _frozen_source  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from project_runtime import prepare_runtime, sha256  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from audit_published_rois import read_rois  # noqa: E402
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped] # noqa: E402

from paper2_alignment.anatomical_path_exposure import inside_ring  # noqa: E402
from run_mosta_path_diagnostic import knn_graph  # noqa: E402

RUN = ROOT / "runs/research/xenium_serial_external_validation_001"
INTAKE = ROOT / "runs/quality/xenium_serial_input_intake_001"
PREVIOUS = ROOT / "runs/research/xenium_serial_path_exposure_001"


def read(path: Path) -> Any:
    """Read an existing UTF-8 report."""
    return json.loads(_frozen_input(path).read_text(encoding="utf-8"))


def check_fits() -> dict[str, Any]:
    """Read back the original seals, values and all 60 fixed-mass plans."""
    for receipt in ("prediction_seal.json", "roi_prediction_seal.json"):
        for name, digest in read(RUN / receipt).items():
            if sha256(_frozen_input(RUN / name)) != digest:
                raise ValueError(f"Immutable fit evidence changed: {name}.")
    arms = ("ambient", "nominal", "inset", "euclidean")
    total = 0
    exact_graph_equality = False
    for name, prefixes in (
        ("sealed_plans.npz", ("",)),
        ("roi_sealed_plans.npz", tuple(f"r{i}_" for i in range(4))),
    ):
        with np.load(_frozen_input(RUN / name), allow_pickle=False) as items:
            for prefix in prefixes:
                for a in arms:
                    plans = items[prefix + a]
                    if (
                        plans.shape != (3, 192, 192)
                        or not np.isfinite(plans).all()
                        or np.any(plans < 0)
                        or not np.allclose(plans.sum(axis=(1, 2)), 0.75, atol=1e-8, rtol=0)
                        or np.any(plans.sum(axis=1) > 1 / 192 + 1e-8)
                        or np.any(plans.sum(axis=2) > 1 / 192 + 1e-8)
                    ):
                        raise ValueError(f"Read-back fit infeasible: {prefix}{a}.")
                    total += len(plans)
            if name == "sealed_plans.npz":
                exact_graph_equality = all(
                    np.array_equal(items["ambient"].view(np.uint64), items[a].view(np.uint64))
                    for a in ("nominal", "inset")
                )
    if not exact_graph_equality:
        raise AssertionError("Saved graph plans do not share exact same-start values.")
    return {"feasible_runs": total, "common_box_same_start_graph_plans_bitwise_equal": True}


def score_arithmetic() -> int:
    """Independent check of all stored coarse errors using published native coordinates."""
    points = read(INTAKE / "reference_quarantine/reference_xy_um.json")["points"]
    box = read(RUN / "independent_structural_scores.json")
    rois = read(RUN / "roi_structural_scores.json")["per_domain"]
    cases = [(box["coarse_interpolation"], [0, 1, 2])]
    cases.extend((r["coarse"], r["in_both_nominal_roi"]) for r in rois if "coarse" in r)
    scalar_checks = 0
    for case, identities in cases:
        for direction, values in case.items():
            targets = points["Rep2" if direction == "forward" else "Rep1"]
            for branch in values["methods"].values():
                for row in branch["rows"]:
                    if row["status"] == "covered":
                        expected = targets[identities[row["landmark_id"]]]
                        error = float(np.linalg.norm(np.asarray(row["prediction_um"]) - expected))
                        if not np.isclose(error, row["point_error_um"], atol=1e-10, rtol=0):
                            raise ValueError("Reported physical error cannot be reproduced.")
                        scalar_checks += 1
    return scalar_checks


def coverage_cause() -> dict[str, Any]:
    """Locate the eligible landmark in ROI 2 against raw cells and selected components."""
    source_file = PREVIOUS / "source_snapshot.py"
    spec = importlib.util.spec_from_file_location("archived_xenium", _frozen_source(source_file))
    if spec is None or spec.loader is None:
        raise ImportError("No archived geometry module.")
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    domain = read(INTAKE / "geometry_input/domain.json")
    calibrate = domain["rep2_to_rep1_domain_anchor_fit"]
    scale = read(INTAKE / "intake_verification.json")[
        "two_native_frames_assay_micrometers_per_image_pixel"
    ]
    shift = np.asarray(calibrate["shift"])
    inverse = np.linalg.inv(np.asarray(calibrate["linear"]))
    records = read(INTAKE / "reference_quarantine/reference_xy_um.json")["points"]
    source_region = dict(read_rois())[2]
    result = {}
    for section in ("Rep1", "Rep2"):
        ring = scale * (source_region if section == "Rep1" else (source_region - shift) @ inverse)
        mark = np.asarray(records[section][1])
        with np.load(
            _frozen_input(INTAKE / f"geometry_input/{section}_native.npz"), allow_pickle=False
        ) as origin:
            xy, ids = origin["xy_um"], origin["cell_ids"]
        with np.load(
            _frozen_input(RUN / f"{section.lower()}_roi_2_paths.npz"), allow_pickle=False
        ) as panel:
            panel_ids = panel["native_cell_ids"]
        nominal_mask = inside_ring(xy, ring)
        inset_mask = nominal_mask & (geometry.distance_to_boundary(xy, ring) >= 30.0)
        inset = np.flatnonzero(inset_mask)
        full = knn_graph(xy, 5)
        _, components = connected_components(full[inset][:, inset], directed=False)
        distances = np.linalg.norm(xy - mark, axis=1)
        nearest = int(np.argmin(distances))
        latest = int(np.argmin(distances[inset]))
        selected = np.flatnonzero(np.isin(ids[inset], panel_ids))
        selected_labels = np.unique(components[selected])
        if len(selected_labels) != 1 or len(selected) != 192:
            raise ValueError("The stored panel was not contained in a single inward component.")
        label = int(selected_labels[0])
        nearest_label = int(components[latest])
        c = components == label
        result[section] = {
            "mark_to_nominal_boundary_um": float(
                geometry.distance_to_boundary(mark[None, :], ring)[0]
            ),
            "nearest_native_cell_um": float(distances[nearest]),
            "nearest_native_cell_in_nominal": bool(nominal_mask[nearest]),
            "nearest_native_cell_in_inset": bool(inset_mask[nearest]),
            "closest_inset_cell_um": float(distances[inset[latest]]),
            "closest_inset_cell_in_selected_component": nearest_label == label,
            "its_inset_component_size": int(np.sum(components == nearest_label)),
            "selected_component_size": int(c.sum()),
            "distance_to_selected_component_um": float(distances[inset[c]].min()),
            "distance_to_192_panel_um": float(distances[inset[selected]].min()),
        }
    return result


def main() -> None:
    """Save a reproducible validation receipt for the two completed solver batches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing", action="store_true")
    opts = parser.parse_args()
    result = {
        "archived_fits": check_fits(),
        "each_public_prediction_error_recalculated": score_arithmetic(),
        "roi_2_coverage_attribution": coverage_cause(),
    }
    target = RUN / "verification.json"
    if opts.verify_existing:
        if read(target) != result:
            raise ValueError("The existing verification differs from read-back.")
    else:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
