"""Bind native image pixels and compare landmark readouts of fixed partial plans."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .transport_landmark_evaluation import Array, evaluate_landmarks


def bind_hires_centers(
    barcodes: Sequence[str],
    lattice: Array,
    positions: Mapping[str, tuple[int, ...]],
    scale: float,
    image_size: tuple[int, int],
) -> Array:
    """Return sealed-order [x,y] hires centers using fullres (row,column) positions.

    Each original position is (in_tissue,array_row,array_col,fullres_y,fullres_x).
    Lattice entries must match the official array row and column exactly.
    Reject missing/duplicate barcodes, off-image centers and invalid scales.
    """
    width, height = image_size
    if (
        not np.isfinite(scale)
        or not 0 < scale <= 1
        or min(width, height) <= 1
        or lattice.shape != (len(barcodes), 2)
        or not len(barcodes)
        or len(set(barcodes)) != len(barcodes)
    ):
        raise ValueError("Invalid image dimensions, scale or frozen spot identities.")
    try:
        values = np.asarray([positions[key] for key in barcodes])
    except KeyError as error:
        raise ValueError("Frozen barcode absent from published positions.") from error
    if (
        values.shape != (len(barcodes), 5)
        or not np.all(values[:, 0] == 1)
        or not np.array_equal(values[:, 1:3], lattice)
    ):
        raise ValueError("Published spot flags or lattice indices differ from the frozen input.")
    centers = scale * values[:, [4, 3]]
    if (
        not np.isfinite(centers).all()
        or np.any(centers < 0)
        or np.any(centers > np.array([width - 1, height - 1]))
    ):
        raise ValueError("A frozen spot center falls outside the native hires image.")
    return centers


def landmark_readout(
    source: Array,
    target: Array,
    source_capacity: Array,
    target_capacity: Array,
    plans: Mapping[str, Array],
    source_landmarks: Array,
    target_landmarks: Array,
    image_diagonals: tuple[float, float],
    source_radii: tuple[float, float],
    expected_mass: float,
) -> dict[str, Any]:
    """Score paired landmarks in both directions on the same geometry-eligible panel.

    Coordinates and radii are native hires pixels. The radius is fixed before
    the landmark labels are opened. Full-panel geometry misses, zero-row
    abstentions and covered errors are reported separately. Unit abstention
    loss is descriptive. Conditional paired contrasts use common coverage.
    """
    if not plans or not all(np.isfinite(r) and r > 0 for r in source_radii):
        raise ValueError("Expected at least one plan and positive finite radii.")
    if (
        source_capacity.shape != (len(source),)
        or target_capacity.shape != (len(target),)
        or not all(
            np.isfinite(c).all() and np.all(c > 0) for c in (source_capacity, target_capacity)
        )
        or not np.isfinite(expected_mass)
        or expected_mass <= 0
    ):
        raise ValueError("Invalid fixed-mass constraints.")
    for plan in plans.values():
        if (
            plan.shape != (len(source), len(target))
            or not np.isfinite(plan).all()
            or np.any(plan < 0)
            or abs(plan.sum() - expected_mass) > 1e-8
            or np.any(plan.sum(axis=1) - source_capacity > 1e-8)
            or np.any(plan.sum(axis=0) - target_capacity > 1e-8)
        ):
            raise ValueError("A plan violates the fixed budget or atom capacities.")
    result: dict[str, Any] = {}
    for reverse, direction in enumerate(("forward", "reverse")):
        atoms = (source, target) if not reverse else (target, source)
        landmarks = (
            (source_landmarks, target_landmarks)
            if not reverse
            else (target_landmarks, source_landmarks)
        )
        capacity = (source_capacity, target_capacity)[reverse]
        methods: dict[str, Any] = {}
        covered_masks = []
        for method, plan in plans.items():
            rows = evaluate_landmarks(
                *atoms,
                capacity,
                plan.T if reverse else plan,
                *landmarks,
                image_diagonals[1 - reverse],
            )["rows"]
            geometry, errors_by_landmark = [], []
            for row in rows:
                distance, error = row["nearest_source_atom_distance"], row["error_target_diagonal"]
                assert isinstance(distance, float) and (error is None or isinstance(error, float))
                is_geometry = distance <= source_radii[reverse]
                is_covered = is_geometry and error is not None
                geometry.append(is_geometry)
                errors_by_landmark.append(error if is_covered else None)
                row["evaluation_error_target_diagonal"] = error if is_covered else None
                row["evaluation_status"] = (
                    "geometry_miss" if not is_geometry else "covered" if is_covered else "zero_row"
                )
            errors = [value for value in errors_by_landmark if value is not None]
            covered_masks.append([value is not None for value in errors_by_landmark])
            methods[method] = {
                "rows": rows,
                "geometry_eligible": sum(geometry),
                "covered": len(errors),
                "geometry_miss": len(rows) - sum(geometry),
                "zero_row": sum(geometry) - len(errors),
                "covered_mean_error": sum(errors) / len(errors) if errors else None,
                "all_landmark_loss": (sum(errors) + len(rows) - len(errors)) / len(rows),
            }
        shared = np.flatnonzero(np.all(covered_masks, axis=0)).tolist()
        for entry in methods.values():
            entry["common_mean_error"] = (
                sum(entry["rows"][k]["evaluation_error_target_diagonal"] for k in shared)
                / len(shared)
                if shared
                else None
            )
        result[direction] = {"common_landmark_indices": shared, "methods": methods}
    return result
