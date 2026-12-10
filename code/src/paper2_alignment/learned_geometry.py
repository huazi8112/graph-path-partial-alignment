"""Numerical components for the frozen learned-geometry diagnosis, not a solver."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]
Metric: TypeAlias = Callable[[Array], Array]
Curve: TypeAlias = Callable[[Array], tuple[Array, Array]]


@dataclass(frozen=True)
class Split:
    """Disjoint graph-row indices; transport markers carry no fitting observations."""

    train: tuple[int, ...]
    validation: tuple[int, ...]
    heldout: tuple[int, ...]


@dataclass(frozen=True)
class CostScale:
    """Statistics fitted on full-domain transport distances, reused for oracle blocks."""

    q99: float
    squared_max: float


@dataclass(frozen=True)
class Integral:
    """Floating-point consistency record; never an interval certificate."""

    status: str
    length: float
    attempts: tuple[tuple[int, float, float], ...]


def split_rows(
    points: list[tuple[Fraction, Fraction]],
    markers: tuple[int, ...],
    side: str,
    period: Fraction,
) -> Split:
    """Partition non-marker positions by the frozen SHA256 key, independently per side.

    points contain exact (t,z), with positive local period. Duplicate positions are
    invalid; inputs must already have the parent graph's exact deduplication.
    Empty fitting/validation/heldout partitions fail instead of being resampled.
    """
    if side not in ("source", "target") or period <= 0:
        raise ValueError("Expected a known side and positive period.")
    canonical = [(t % period, z) for t, z in points]
    if len(set(canonical)) != len(canonical):
        raise ValueError("Duplicate canonical positions.")
    if len(set(markers)) != len(markers) or any(i < 0 or i >= len(points) for i in markers):
        raise ValueError("Invalid transport marker indices.")
    excluded = set(markers)
    groups: list[list[int]] = [[], [], []]
    for i, (t, z) in enumerate(canonical):
        if i in excluded:
            continue
        key = (
            f"p05_learned_geometry_v1|{side}|{t.numerator}/{t.denominator}"
            f"|{z.numerator}/{z.denominator}"
        )
        bucket = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") % 10
        groups[0 if bucket < 8 else 1 if bucket == 8 else 2].append(i)
    if not all(groups):
        raise ValueError("HOLD: an empty partition cannot be resampled.")
    return Split(*(tuple(group) for group in groups))


def pullback(jacobian: Array) -> Array:
    """Return J^T J for finite Jacobians of shape (N, feature_dim, 2).

    Positive semidefiniteness does not imply positive definiteness or full rank.
    """
    j = np.asarray(jacobian, dtype=np.float64)
    if j.ndim != 3 or j.shape[0] == 0 or j.shape[1] == 0 or j.shape[2] != 2:
        raise ValueError("Expected nonempty (N, feature_dim, 2) Jacobians.")
    if not np.isfinite(j).all():
        raise ValueError("Nonfinite Jacobian.")
    return np.einsum("nfi,nfj->nij", j, j)


def _metric_array(metric: Array) -> Array:
    g = np.asarray(metric, dtype=np.float64)
    if g.ndim != 3 or g.shape[1:] != (2, 2) or not len(g):
        raise ValueError("Expected nonempty (N,2,2) metric tensors.")
    if not np.isfinite(g).all() or not np.allclose(g, g.transpose(0, 2, 1), rtol=0, atol=1e-12):
        raise ValueError("Metric tensors must be finite and symmetric.")
    if np.any(np.linalg.eigvalsh(g) < -1e-12):
        raise ValueError("Indefinite tensor.")
    return g


def fit_alpha(full_q0_metric: Array) -> float:
    """Fit lower median trace/2 on full q0 graph, with the frozen 1e-12 floor."""
    g = _metric_array(full_q0_metric)
    values = np.trace(g, axis1=1, axis2=2) / 2
    index = (len(values) - 1) // 2
    return max(float(np.partition(values, index)[index]), 1e-12)


def transform_metric(metric: Array, arm: str, alpha: float) -> Array:
    """Apply one explicit metric arm; alpha is pre-fitted, not re-estimated here."""
    g = _metric_array(metric)
    if not np.isfinite(alpha) or alpha < 1e-12:
        raise ValueError("Invalid frozen alpha.")
    if arm == "raw_JtJ":
        return g.copy()
    if arm == "trace_scaled_JtJ":
        return g / alpha
    if arm == "trace_scaled_JtJ_plus_0_01_I":
        return g / alpha + 0.01 * np.eye(2)
    raise ValueError("Unknown metric arm.")


def _distances(distances: Array) -> Array:
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 2 or len(d) < 2 or d.shape[0] != d.shape[1]:
        raise ValueError("Expected square distances for at least two transport nodes.")
    if not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Distances must be finite and nonnegative.")
    if not np.allclose(d, d.T, rtol=0, atol=1e-12) or not np.allclose(
        np.diag(d), 0, rtol=0, atol=1e-12
    ):
        raise ValueError("Distances must be symmetric with zero diagonal.")
    return d


def fit_cost_scale(full_distances: Array) -> CostScale:
    """Fit side-specific scale from full transport distances, never from oracle support."""
    d = _distances(full_distances)
    q = float(np.quantile(d[np.triu_indices_from(d, 1)], 0.99, method="linear"))
    maximum = float(np.max((d / (q + 1e-12)) ** 2))
    if q <= 0 or maximum <= 0:
        raise ValueError("HOLD: all transport distances vanish.")
    return CostScale(q, maximum)


def distance_cost(distances: Array, scale: CostScale | None = None) -> Array:
    """Return D^2, or the explicitly normalized cost with pre-fitted full-side statistics."""
    d = _distances(distances)
    if scale is None:
        return d**2
    if not np.isfinite([scale.q99, scale.squared_max]).all():
        raise ValueError("Invalid cost scale.")
    if scale.q99 <= 0 or scale.squared_max <= 0:
        raise ValueError("Nonpositive cost scale.")
    return (d / (scale.q99 + 1e-12)) ** 2 / (scale.squared_max + 1e-12)


def annulus_curve(radius: float, t: float, z: float, dt: float, dz: float) -> Curve:
    """Return a short-lift edge curve and its ambient derivative.

    Physical radius is R+z(lambda). Caller must supply the parent graph's legal
    short lift and domain; this function does not rebuild edges or infer support.
    """
    if not np.isfinite([radius, t, z, dt, dz]).all():
        raise ValueError("Nonfinite curve parameter.")
    if radius <= 0 or min(radius + z, radius + z + dz) <= 0:
        raise ValueError("Curve meets the polar singularity.")

    def evaluate(lam: Array) -> tuple[Array, Array]:
        angle = (t + lam * dt) / radius
        height = z + lam * dz
        e = np.column_stack([np.cos(angle), np.sin(angle)])
        tangent = np.column_stack([-np.sin(angle), np.cos(angle)])
        x = (radius + height)[:, None] * e
        velocity = dz * e + ((radius + height) * dt / radius)[:, None] * tangent
        return x, velocity

    return evaluate


def curve_length(curve: Curve, metric: Metric) -> Integral:
    """Integrate a legal curve with frozen 8/16 Gauss-Legendre consistency checks.

    Depth is at most four. Agreement is numerical-only, not an error bound.
    Negative, nonfinite or zero lengths fail instead of adding hidden jitter.
    """
    attempts: list[tuple[int, float, float]] = []
    for depth in range(5):
        lengths = []
        count = 2**depth
        for order in (8, 16):
            nodes, weights = np.polynomial.legendre.leggauss(order)
            lam = ((np.arange(count)[:, None] + (nodes + 1) / 2) / count).ravel()
            x, velocity = curve(lam)
            if x.shape != (len(lam), 2) or velocity.shape != x.shape:
                raise ValueError("Curve must return (N,2) positions and derivatives.")
            g = _metric_array(metric(x))
            if g.shape[0] != len(lam):
                raise ValueError("Metric and curve batch sizes differ.")
            q = np.einsum("ni,nij,nj->n", velocity, g, velocity)
            if not np.isfinite(q).all() or np.any(q < 0):
                raise ValueError("Nonfinite or negative squared curve speed.")
            length = float(np.sum(np.sqrt(q).reshape(count, order) @ weights) / (2 * count))
            if not np.isfinite(length) or length <= 0:
                raise ValueError("HOLD: nonpositive numerical edge length.")
            lengths.append(length)
        w8, w16 = lengths
        attempts.append((depth, w8, w16))
        if abs(w8 - w16) <= 1e-10 + 1e-6 * abs(w16):
            return Integral("numerical_consistent", w16, tuple(attempts))
    return Integral("unresolved", lengths[1], tuple(attempts))


def hard_objective(plan: tuple[tuple[int, int], ...], cx: Array, cy: Array) -> float:
    """Evaluate four equal-mass pairs: normalized objective is sum of 16 terms / 16.

    C inputs already contain squared distances or the defined cost normalization.
    No second squaring of distances here; only the squared difference is applied.
    """
    x, y = np.asarray(cx), np.asarray(cy)
    if len(plan) != 4 or len({i for i, _ in plan}) != 4 or len({j for _, j in plan}) != 4:
        raise ValueError("Expected four pairs without source/target reuse.")
    for matrix in (x, y):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Expected square cost matrices.")
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite cost matrix.")
    if any(i < 0 or i >= len(x) or j < 0 or j >= len(y) for i, j in plan):
        raise ValueError("Plan index outside cost domain.")
    return float(sum((x[i, k] - y[j, l]) ** 2 for i, j in plan for k, l in plan) / 16)
