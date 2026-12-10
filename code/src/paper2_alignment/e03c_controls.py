"""Fixed E03-C scale controls and coordinate-only synthetic initializations."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .mechanism_controls import make_mechanism_pair, normalize_relation_pair
from .relations import squared_distances

FloatArray: TypeAlias = NDArray[np.float64]


def reference_scaled_pair(
    source: FloatArray, target: FloatArray, reference_rms: float
) -> tuple[FloatArray, FloatArray, float]:
    """Match a fixed unlabeled RMS reference, preserving the cross-side ratio."""
    if not np.isfinite(reference_rms) or reference_rms <= 1e-12:
        raise ValueError("Reference RMS must be finite and above the fixed floor.")
    _, _, divisor = normalize_relation_pair(source, target)
    factor = reference_rms / divisor
    return source * factor, target * factor, factor


def circle_coordinates(points: FloatArray) -> tuple[FloatArray, float]:
    """Fit an algebraic circle and return normalized 2D coordinates and RMS residual.

    This is a synthetic geometry prior, not a general registration or manifold
    method. Partial noncircular inputs may have biased centers.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("At least three two-dimensional points are required.")
    if not np.isfinite(points).all():
        raise ValueError("Coordinates must be finite.")
    design = np.column_stack((2 * points, np.ones(len(points))))
    solution, _, rank, _ = np.linalg.lstsq(design, np.sum(points**2, axis=1), rcond=None)
    if rank != 3:
        raise ValueError("Circle initialization requires noncollinear coordinates.")
    centered = points - solution[:2]
    radius = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    if not np.isfinite(radius) or radius <= 1e-12:
        raise ValueError("Degenerate fitted radius.")
    unit = centered / radius
    residual = float(np.sqrt(np.mean((np.linalg.norm(unit, axis=1) - 1) ** 2)))
    return unit, residual


def angular_initial_plans(
    source_coordinates: FloatArray,
    target_coordinates: FloatArray,
    source_mass: FloatArray,
    target_mass: FloatArray,
    mass: float,
    orientation_count: int,
) -> tuple[dict[str, FloatArray], dict[str, Any]]:
    """Build 2K partial-OT starts from coordinates, capacities and known mass only.

    For K regular-polygon orientations, both rotations and reflections are tried.
    K is frozen in configuration, not estimated using IDs. Each start uses one
    linear oracle with positive costs. No expression, relation or truth IDs enter.
    """
    from ot.partial import partial_wasserstein  # type: ignore[import-untyped]

    if not isinstance(orientation_count, int) or not 4 <= orientation_count <= 128:
        raise ValueError("Orientation count must be an integer in [4, 128].")
    xa, error_a = circle_coordinates(source_coordinates)
    xb, error_b = circle_coordinates(target_coordinates)
    a, b = np.asarray(source_mass, dtype=float), np.asarray(target_mass, dtype=float)
    if a.shape != (len(xa),) or b.shape != (len(xb),):
        raise ValueError("Capacities do not match coordinates.")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or min(a.min(), b.min()) < 0:
        raise ValueError("Capacities must be finite and nonnegative.")
    if not np.isfinite(mass) or mass <= 0 or mass > min(a.sum(), b.sum()) + 1e-12:
        raise ValueError("Invalid fixed transported mass.")
    angles_a = np.mod(np.arctan2(xa[:, 1], xa[:, 0]), 2 * np.pi)
    angles_b = np.mod(np.arctan2(xb[:, 1], xb[:, 0]), 2 * np.pi)
    target_unit = np.column_stack((np.cos(angles_b), np.sin(angles_b)))
    plans: dict[str, FloatArray] = {}
    for sign, label in ((1, "rotation"), (-1, "reflection")):
        for index in range(orientation_count):
            angle = (
                sign * angles_a
                + float(angles_b.min())
                - sign * float(angles_a.min())
                + 2 * np.pi * index / orientation_count
            )
            rotated = np.column_stack((np.cos(angle), np.sin(angle)))
            cost = np.ascontiguousarray(1 + squared_distances(rotated, target_unit))
            plans[f"geometric_{label}_{index:02d}"] = partial_wasserstein(
                a, b, cost, m=mass, nb_dummies=1, numItermax=200000
            )
    return plans, {
        "source_circle_fit_residual": error_a,
        "target_circle_fit_residual": error_b,
        "linear_oracle_calls": 2 * orientation_count,
        "prior": "circle fit plus fixed angular grid; no IDs or molecular data",
    }


def validation_pair(seed: int, mode: str, config: dict[str, Any]) -> dict[str, np.ndarray]:
    """Generate a reserved wedge relation and mildly irregular polygon.

    Compared with development, both the relation mechanism and sampled geometry
    change; this is a transfer stress test, not attribution to a single factor.
    All points still share a latent synthetic construction. No biological claim.
    """
    n = config["validation_reference_count"]
    pair = make_mechanism_pair(
        seed, mode, n, config["potential_noise"], config["contrast"], config["bandwidth"]
    )
    rng = np.random.default_rng(seed + 30000)
    theta = 2 * np.pi * np.arange(n) / n + rng.normal(0, config["angle_jitter"], n)
    radius = 1 + rng.normal(0, config["radial_jitter"], n)
    coordinates = radius[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
    latent = rng.uniform(-0.9, 0.9, (n, 2))
    va = np.clip(latent + rng.normal(0, config["potential_noise"], (n, 2)), -1, 1)
    vb = np.clip(latent + rng.normal(0, config["potential_noise"], (n, 2)), -1, 1)
    if mode == "reversed":
        vb = vb[:, ::-1]
    if mode == "absent":
        va, vb = np.zeros((n, 2)), np.zeros((n, 2))
    rotation = np.array([[np.cos(0.53), -np.sin(0.53)], [np.sin(0.53), np.cos(0.53)]])
    ia, ib = pair["source_ids"], pair["target_ids"]
    xa, xb = coordinates[ia], coordinates[ib] @ rotation.T

    def relation(points: FloatArray, potentials: FloatArray) -> FloatArray:
        spatial = np.exp(-squared_distances(points) / (2 * config["bandwidth"] ** 2))
        wedge = np.outer(potentials[:, 0], potentials[:, 1]) - np.outer(
            potentials[:, 1], potentials[:, 0]
        )
        matrix = spatial * (1 + config["contrast"] * wedge)
        np.fill_diagonal(matrix, 0)
        return matrix

    pair.update(
        source_coordinates=xa,
        target_coordinates=xb,
        source_geometry=squared_distances(xa) / 4,
        target_geometry=squared_distances(xb) / 4,
        source_relation=relation(xa, va[ia]),
        target_relation=relation(xb, vb[ib]),
    )
    return pair
