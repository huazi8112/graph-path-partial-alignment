"""Bind withheld landmark eligibility to changed endpoint distances on a fixed panel."""

from __future__ import annotations

from typing import TypedDict

import numpy as np

from .transport_landmark_evaluation import Array


class ExposureCoverage(TypedDict):
    """Counts and zero-based indices in the frozen eligible landmark order."""

    exposed_endpoint_count: int
    changed_pair_count: int
    eligible_landmark_count: int
    geometry_eligible_indices: list[int]
    exposed_geometry_eligible_indices: list[int]


def exposure_coverage(
    atoms: Array,
    reference: Array,
    full_distances: Array,
    restricted_distances: Array,
    radius_pixels: float,
    tolerance_pixels: float,
) -> ExposureCoverage:
    """Locate geometrically scorable landmarks at exposed endpoints in one direction.

    The two distance tables are finite native-pixel matrices in the same order
    as the fixed atoms. A source endpoint is exposed if any of its distances
    lengthens beyond the frozen tolerance. Use the readout's native pixel
    radius and lowest-index rule for exact nearest-atom ties. Actual common
    coverage also requires nonzero row mass in every fitted plan.
    """
    count = len(atoms)
    if (
        count < 2
        or atoms.shape != (count, 2)
        or reference.ndim != 2
        or reference.shape[1:] != (2,)
        or not len(reference)
        or full_distances.shape != (count, count)
        or restricted_distances.shape != (count, count)
        or not all(
            np.isfinite(table).all()
            for table in (atoms, reference, full_distances, restricted_distances)
        )
        or not np.isfinite(radius_pixels)
        or radius_pixels <= 0
        or not np.isfinite(tolerance_pixels)
        or tolerance_pixels < 0
    ):
        raise ValueError("Invalid frozen coordinates, distance arrays or exposure units.")
    difference = restricted_distances - full_distances
    if np.any(difference < -tolerance_pixels):
        raise ValueError("Restriction shortened a fixed-panel distance beyond tolerance.")
    changed = np.triu(difference > tolerance_pixels, k=1)
    affected = changed.any(axis=0) | changed.any(axis=1)
    offset = atoms[None, :, :] - reference[:, None, :]
    distances = np.hypot(offset[:, :, 0], offset[:, :, 1])
    nearest = np.argmin(distances, axis=1)
    within = distances[np.arange(len(reference)), nearest] <= radius_pixels
    return {
        "exposed_endpoint_count": int(np.count_nonzero(affected)),
        "changed_pair_count": int(np.count_nonzero(changed)),
        "eligible_landmark_count": len(reference),
        "geometry_eligible_indices": np.flatnonzero(within).tolist(),
        "exposed_geometry_eligible_indices": np.flatnonzero(within & affected[nearest]).tolist(),
    }
