"""Fixed geometry masks, independent count draws and truth-only controlled scoring."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]

Array: TypeAlias = NDArray[np.float64]
Ids: TypeAlias = NDArray[np.int64]
Mask: TypeAlias = NDArray[np.bool_]


def largest_component(graph: Any, mask: Mask) -> Mask:
    """Retain the largest induced component; equal sizes use the lowest native row.

    ``graph`` is an N by N undirected adjacency; ``mask`` has N Boolean entries.
    Returns a mask in native row order. An empty induced domain raises ValueError.
    """
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise ValueError("Empty path domain")
    count, labels = connected_components(graph[rows][:, rows], directed=False)
    sizes = np.bincount(labels, minlength=count)
    chosen = int(np.argmax(sizes))
    out = np.zeros(len(mask), dtype=bool)
    out[rows[labels == chosen]] = True
    return out


def observation_domains(xy: Array, graph: Any, family: str) -> tuple[Mask, Mask]:
    """Construct two prespecified geometric masks without reading expression or truth.

    Coordinates are N by 2 native array pitches. Each returned N-mask is connected.
    Unknown families and nonfinite/malformed coordinates raise ValueError.
    """
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Require finite N by 2 coordinates")
    x, y = xy.T
    if family == "crop":
        source = x <= np.quantile(x, 0.8)
        target = x >= np.quantile(x, 0.2)
    elif family == "notch":
        middle = (y >= np.quantile(y, 0.3)) & (y <= np.quantile(y, 0.7))
        source = ~((x >= np.quantile(x, 0.7)) & middle)
        target = ~((x <= np.quantile(x, 0.3)) & middle)
    else:
        raise ValueError("Unknown fixed domain family")
    return largest_component(graph, source), largest_component(graph, target)


def endpoint_views(
    source_domain: Mask, target_domain: Mask, n: int, mass: float, seed: int
) -> tuple[Ids, Ids]:
    """Sample exact known overlap from two masks and independently permute row orders.

    Unit capacities are 1/n; mass*n must be an integer in (0,n). The generator may
    use parent IDs to construct truth; fitting never receives these reference arrays.
    Insufficient common/private pools or invalid budgets raise ValueError.
    """
    k = round(n * mass)
    if not np.isclose(k, n * mass) or not 0 < k < n:
        raise ValueError("Require integral partial overlap")
    pools = [
        np.flatnonzero(source_domain & target_domain),
        np.flatnonzero(source_domain & ~target_domain),
        np.flatnonzero(target_domain & ~source_domain),
    ]
    if any(len(pool) < needed for pool, needed in zip(pools, (k, n - k, n - k))):
        raise ValueError("Insufficient fixed common or private pool")
    rng = np.random.default_rng(seed)
    shared, left, right = [rng.permutation(pool) for pool in pools]
    source = np.concatenate((shared[:k], left[: n - k]))
    target = np.concatenate((shared[:k], right[: n - k]))
    return rng.permutation(source), rng.permutation(target)


def multinomial_frame(counts: Array, pseudocount: float, seed: int) -> Array:
    """Draw an independent parent-wide count frame, preserving each selected library.

    ``counts`` is N by G nonnegative integer-valued counts, with positive row sums.
    The shape and units are unchanged. Smoothing is a declared generative perturbation,
    not preprocessing added secretly to the observed input. Invalid counts raise ValueError.
    """
    if (
        counts.ndim != 2
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or not np.equal(counts, np.floor(counts)).all()
        or np.any(counts.sum(1) <= 0)
        or pseudocount < 0
    ):
        raise ValueError("Require nonnegative integer counts and positive libraries")
    rng = np.random.default_rng(seed)
    return np.asarray(
        [
            rng.multinomial(
                int(row.sum()), (row + pseudocount) / (row.sum() + len(row) * pseudocount)
            )
            for row in counts
        ],
        dtype=np.float64,
    )


def receiver_scores(
    plan: Array, source_ids: Ids, target_ids: Ids, sx: Array, ty: Array
) -> dict[str, Any]:
    """Evaluate saved partial mass, coverage and abstentions against parent identities.

    A plan is n by n; coordinates are n by 2 in native array pitches. IDs are unique.
    Conditional errors use only covered known receivers. Rejection loss scores every
    known receiver, using error/receiving-view diagonal or unit penalty if uncovered.
    This function neither fits nor changes a coupling. Invalid arrays raise ValueError.
    """
    if (
        plan.shape != (len(source_ids), len(target_ids))
        or len(np.unique(source_ids)) != len(source_ids)
        or len(np.unique(target_ids)) != len(target_ids)
        or not np.isfinite(plan).all()
        or np.any(plan < 0)
        or plan.sum() <= 0
    ):
        raise ValueError("Invalid scored coupling or reference IDs")
    r, c = plan.sum(1), plan.sum(0)
    source_known, target_known = np.isin(source_ids, target_ids), np.isin(target_ids, source_ids)
    pred_t = np.divide(plan.T @ sx, c[:, None], out=np.zeros_like(ty), where=c[:, None] > 1e-12)
    pred_s = np.divide(plan @ ty, r[:, None], out=np.zeros_like(sx), where=r[:, None] > 1e-12)
    e_t, e_s = np.linalg.norm(pred_t - ty, axis=1), np.linalg.norm(pred_s - sx, axis=1)
    l_t, l_s = float(np.linalg.norm(np.ptp(ty, axis=0))), float(np.linalg.norm(np.ptp(sx, axis=0)))
    if min(l_t, l_s) <= 0:
        raise ValueError("Degenerate receiving coordinate frame")
    return {
        "identity_mass": float(plan[np.equal.outer(source_ids, target_ids)].sum() / plan.sum()),
        "support_mass": float((r[source_known].sum() + c[target_known].sum()) / (2 * plan.sum())),
        "source_known": source_known,
        "target_known": target_known,
        "source_covered": r > 1e-12,
        "target_covered": c > 1e-12,
        "source_errors": e_s,
        "target_errors": e_t,
        "source_rejection_loss": float(np.where(r > 1e-12, e_s / l_s, 1)[source_known].mean()),
        "target_rejection_loss": float(np.where(c > 1e-12, e_t / l_t, 1)[target_known].mean()),
    }
