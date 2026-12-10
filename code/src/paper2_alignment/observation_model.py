"""Observable inputs and generator-only annular deformations; no fitting or matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]


def _coordinates(points: Array) -> Array:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("Expected nonempty (N,2) coordinates.")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite coordinates.")
    return values


@dataclass(frozen=True)
class SliceObservation:
    """Prediction whitelist: (N,2) xy, (N,p) features, marked IDs and known mass.

    Hidden generator radius, latent coordinates, warp and correspondence are
    deliberately absent. This interface separation is not operating-system
    isolation and cannot prove that a future caller never reads hidden records.
    """

    coordinates: Array
    features: Array
    markers: tuple[int, ...]
    capacities: Array
    mass: float
    center: tuple[float, float] = (0.0, 0.0)

    def validate(self) -> None:
        """Reject malformed public observations; do not estimate hidden support."""
        xy = _coordinates(self.coordinates)
        feat = np.asarray(self.features)
        n = len(self.markers)
        if feat.ndim != 2 or feat.shape[0] != len(xy) or feat.shape[1] < 2:
            raise ValueError("Features must have shape (N,p), p>=2.")
        if not np.isfinite(feat).all():
            raise ValueError("Nonfinite observed features.")
        if n < 2 or len(set(self.markers)) != n:
            raise ValueError("Expected distinct transport markers.")
        if any(i < 0 or i >= len(xy) for i in self.markers):
            raise ValueError("Marker outside geometry.")
        if self.capacities.shape != (n,) or not np.isfinite(self.capacities).all():
            raise ValueError("Capacity dimensions or finiteness differ.")
        if np.any(self.capacities <= 0) or not np.isfinite(self.mass):
            raise ValueError("Positive capacities and finite mass required.")
        if not 0 < self.mass <= float(self.capacities.sum()):
            raise ValueError("Infeasible fixed mass.")
        if len(self.center) != 2 or not np.isfinite(self.center).all():
            raise ValueError("Known chart center must be finite.")


def _annular(
    points: Array, radius: float, halfwidth: float, strength: float
) -> tuple[Array, Array, Array]:
    xy = _coordinates(points)
    if not np.isfinite([radius, halfwidth, strength]).all():
        raise ValueError("Nonfinite generator parameters.")
    if not radius > 2 * halfwidth > 0 or abs(strength) >= 0.5:
        raise ValueError("Require R>2h>0 and |eta|<1/2.")
    r = np.linalg.norm(xy, axis=1)
    if np.any(r < radius - halfwidth - 1e-12) or np.any(r > radius + halfwidth + 1e-12):
        raise ValueError("Coordinates outside generator annulus.")
    return xy, r, xy / r[:, None]


def radial_warp(points: Array, radius: float, halfwidth: float, strength: float) -> Array:
    """Generator only: boundary-fixing nonlinear radial map, keeping angular order.

    Parameters are hidden simulator calibration. The predictor receives only the
    returned coordinates and observed features, never this calibration.
    """
    xy, r, unit = _annular(points, radius, halfwidth, strength)
    z = r - radius
    observed = r + strength * unit[:, 0] * (halfwidth**2 - z * z) / halfwidth
    return xy * (observed / r)[:, None]


def inverse_radial_warp(points: Array, radius: float, halfwidth: float, strength: float) -> Array:
    """Generator/oracle only: stable inverse quadratic, including zero strength."""
    _, r, unit = _annular(points, radius, halfwidth, strength)
    value = (r - radius) / halfwidth
    a = strength * unit[:, 0]
    disc = 1 - 4 * a * (value - a)
    if np.any(disc <= 0):
        raise ValueError("Nonpositive inverse discriminant.")
    latent = 2 * (value - a) / (1 + np.sqrt(disc))
    return unit * (radius + halfwidth * latent)[:, None]


def warp_jacobian(points: Array, radius: float, halfwidth: float, strength: float) -> Array:
    """Generator only: D Psi at canonical coordinates, shape (N,2,2)."""
    _, r, unit = _annular(points, radius, halfwidth, strength)
    z = r - radius
    projection = np.einsum("ni,nj->nij", unit, unit)
    transverse = np.eye(2) - projection
    w = unit[:, 0]
    grad_w = (np.array([1.0, 0.0]) - w[:, None] * unit) / r[:, None]
    observed = r + strength * w * (halfwidth**2 - z * z) / halfwidth
    grad_r = (1 - 2 * strength * w * z / halfwidth)[:, None] * unit + strength * (
        (halfwidth**2 - z * z) / halfwidth
    )[:, None] * grad_w
    return np.einsum("ni,nj->nij", unit, grad_r) + (observed / r)[:, None, None] * transverse


def cylinder_field(points: Array, radius: float, rotation: Array) -> tuple[Array, Array]:
    """Generator field and Jacobian before observation warp, (N,3), (N,3,2).

    The orthogonal channel transform changes feature identities while preserving
    the within-modality pullback metric. Across different R, shared feature chord
    distances need not agree even when shared intrinsic metrics agree.
    """
    xy = _coordinates(points)
    q = np.asarray(rotation, dtype=np.float64)
    if q.shape != (3, 3) or not np.isfinite(q).all():
        raise ValueError("Expected finite (3,3) feature transform.")
    if not np.allclose(q.T @ q, np.eye(3), rtol=0, atol=1e-12):
        raise ValueError("Feature transform must be orthogonal.")
    r = np.linalg.norm(xy, axis=1)
    if radius <= 0 or np.any(r <= 0):
        raise ValueError("Positive radius away from the origin required.")
    unit = xy / r[:, None]
    values = np.column_stack([radius * unit, r - radius])
    jacobian = np.empty((len(xy), 3, 2), dtype=np.float64)
    jacobian[:, :2, :] = (radius / r)[:, None, None] * (
        np.eye(2) - np.einsum("ni,nj->nij", unit, unit)
    )
    jacobian[:, 2, :] = unit
    return values @ q.T, np.einsum("ab,nbc->nac", q, jacobian)


def observed_field_and_jacobian(
    observed: Array, radius: float, halfwidth: float, strength: float, rotation: Array
) -> tuple[Array, Array]:
    """Generator/oracle F=Phi o Psi^-1 and J, never a learned-field estimator."""
    canonical = inverse_radial_warp(observed, radius, halfwidth, strength)
    values, jac = cylinder_field(canonical, radius, rotation)
    derivative = warp_jacobian(canonical, radius, halfwidth, strength)
    return values, np.einsum("nfi,nij->nfj", jac, np.linalg.inv(derivative))
