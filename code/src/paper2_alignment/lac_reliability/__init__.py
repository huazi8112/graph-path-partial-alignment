"""Observation-only reliability weighting and common mass estimate for P10-3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paper2_alignment.lac_ot import AdaptiveCost, AdaptivePatches, build_cost
from paper2_alignment.local_geometry_ot import Array


@dataclass(frozen=True)
class RootReliability:
    """Root-level quantities in observation row order."""

    gap: Array
    effective_size: Array
    jackknife_relative: Array
    reliability: Array


@dataclass(frozen=True)
class ReliableCost:
    """Full edge cost and the frozen LAC geometry used to construct it."""

    cost: Array
    edge_reliability: Array
    geometry: AdaptiveCost
    source: RootReliability
    target: RootReliability


def root_reliability(
    points: Array, patches: AdaptivePatches, gap_scale: float, spectrum_scale: float
) -> RootReliability:
    """Measure KNN separation, white leverage dispersion and leave-one-out covariance change.

    Coordinates have shape (n, d). Leave-one-out change is in the original
    covariance's whitened frame, and is diagnostic only. Invalid roots get zero
    effective size, zero stored leave-one-out change and zero reliability.
    """
    if gap_scale <= 0 or spectrum_scale <= 0:
        raise ValueError("Reliability scales must be positive.")
    n, d = points.shape
    k = patches.members.shape[1] - 1
    if k + 1 >= n:
        raise ValueError("A competing K+1 neighbor is needed for the separation diagnostic.")
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    ranked = np.partition(distances, (k - 1, k), axis=1)
    last, next_one = ranked[:, k - 1], ranked[:, k]
    gap = np.divide(next_one - last, last, out=np.zeros(n), where=last > 0)
    effective, jackknife = np.zeros(n), np.zeros(n)
    for i in np.flatnonzero(patches.valid):
        offsets = points[patches.members[i, 1:]] - points[i]
        basis = np.linalg.svd(offsets, full_matrices=False)[0]
        leverage = np.sum(basis**2, axis=1)
        effective[i] = d**2 / np.sum(leverage**2)
        # In this frame S is the identity, and removing row r rescales the sum.
        jackknife[i] = np.max(
            np.abs(
                np.linalg.eigvalsh(
                    (np.eye(d)[None] - k * basis[:, :, None] * basis[:, None, :]) / (k - 1)
                )
            )
        )
    reliability = (
        np.clip(gap / gap_scale, 0, 1)
        * np.clip(patches.eigen_ratio / spectrum_scale, 0, 1)
        * np.clip((effective - d) / (k - d), 0, 1)
    )
    return RootReliability(gap, effective, jackknife, reliability)


def reliable_cost(
    source: Array,
    target: Array,
    expression: Array,
    *,
    neighbors: int,
    ridge: float,
    min_ratio: float,
    weight: float,
    gap_scale: float,
    spectrum_scale: float,
) -> ReliableCost:
    """Fuse expression and fixed LAC geometry using the smaller root reliability.

    Returns a full (n_source, n_target) finite cost. Zero reliability gives
    precisely the expression cost on that edge without deleting it.
    """
    frozen = build_cost(
        source,
        target,
        expression,
        neighbors=neighbors,
        ridge=ridge,
        min_ratio=min_ratio,
        weight=weight,
    )
    x = root_reliability(source, frozen.source, gap_scale, spectrum_scale)
    y = root_reliability(target, frozen.target, gap_scale, spectrum_scale)
    edge = np.minimum(x.reliability[:, None], y.reliability[None, :])
    return ReliableCost(
        expression + weight * edge * (frozen.geometry - expression), edge, frozen, x, y
    )


def mutual_budget(
    cost: Array, expression_discrepancy: Array, rms_cutoff: float, margin: float
) -> list[tuple[int, int]]:
    """Return mutually isolated low-expression-discrepancy edges, not a plan constraint.

    Costs are dimensionless. Discrepancy is mean squared expression difference
    and the cutoff is in RMS units. All rows and columns must have two candidates.
    """
    if (
        cost.ndim != 2
        or min(cost.shape) < 2
        or expression_discrepancy.shape != cost.shape
        or not np.isfinite(cost).all()
        or not np.isfinite(expression_discrepancy).all()
        or not np.isfinite(rms_cutoff)
        or not np.isfinite(margin)
        or rms_cutoff < 0
        or margin <= 0
    ):
        raise ValueError("Invalid cost domain or mass-estimation thresholds.")
    row_choice, col_choice = np.argmin(cost, axis=1), np.argmin(cost, axis=0)
    row_top, col_top = np.partition(cost, 1, axis=1)[:, :2], np.partition(cost, 1, axis=0)[:2]
    return [
        (i, int(j))
        for i, j in enumerate(row_choice)
        if col_choice[j] == i
        and row_top[i, 1] - row_top[i, 0] >= margin
        and col_top[1, j] - col_top[0, j] >= margin
        and expression_discrepancy[i, j] <= rms_cutoff**2
    ]
