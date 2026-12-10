"""Fixed-m partial GW with explicit candidate and start budgets; no truth inputs."""

from __future__ import annotations

import importlib
import itertools
import warnings
from fractions import Fraction
from typing import Any, TypeAlias

import numpy as np

from .observation_model import Array

Plan: TypeAlias = tuple[tuple[int, int], ...]


def hard_plans(nx: int, ny: int, k: int = 4) -> tuple[Plan, ...]:
    """Enumerate each size-k injective partial matching exactly once."""
    if not 1 <= k <= min(nx, ny):
        raise ValueError("Invalid hard matching cardinality.")
    return tuple(
        tuple(zip(source, target))
        for source in itertools.combinations(range(nx), k)
        for target in itertools.permutations(range(ny), k)
    )


def plan_matrix(plan: Plan, nx: int, ny: int, atom: float) -> Array:
    """Embed a hard matching with per-pair mass atom; capacities are not renormalized."""
    if atom <= 0 or len(set(i for i, _ in plan)) != len(plan):
        raise ValueError("Invalid source matching.")
    if len(set(j for _, j in plan)) != len(plan):
        raise ValueError("Invalid target matching.")
    result = np.zeros((nx, ny), dtype=np.float64)
    for i, j in plan:
        if not (0 <= i < nx and 0 <= j < ny):
            raise ValueError("Index outside matching domain.")
        result[i, j] = atom
    return result


def feasible(plan: Array, p: Array, q: Array, mass: float, tolerance: float = 1e-9) -> bool:
    """Check finite nonnegative plan, original capacities and known total mass."""
    return bool(
        plan.shape == (len(p), len(q))
        and np.isfinite(plan).all()
        and plan.min() >= -tolerance
        and abs(float(plan.sum()) - mass) <= tolerance
        and np.all(plan.sum(1) <= p + tolerance)
        and np.all(plan.sum(0) <= q + tolerance)
    )


def objective(cx: Array, cy: Array, plan: Array, mass: float) -> float:
    """Four-index squared-cost-difference objective /m^2; C must already be D^2."""
    if mass <= 0 or plan.shape != (len(cx), len(cy)):
        raise ValueError("Invalid objective dimensions or mass.")
    for cost in (cx, cy):
        if cost.ndim != 2 or cost.shape[0] != cost.shape[1] or not np.isfinite(cost).all():
            raise ValueError("Finite square costs required.")
    kernel = (cx[:, None, :, None] - cy[None, :, None, :]) ** 2
    return float(np.einsum("ijkl,ij,kl->", kernel, plan, plan) / mass**2)


def hard_scores(cx: Array, cy: Array, plans: tuple[Plan, ...]) -> Array:
    """Vectorized floating hard objective for equal atom masses, not a certificate."""
    if not plans:
        raise ValueError("No hard candidates.")
    ids = np.asarray(plans, dtype=int)
    k = ids.shape[1]
    a, b = ids[:, :, 0], ids[:, :, 1]
    return (
        np.mean(
            (cx[a[:, :, None], a[:, None, :]] - cy[b[:, :, None], b[:, None, :]]) ** 2,
            axis=(1, 2),
        ).reshape(len(plans))
        if k
        else np.zeros(0)
    )


def decode_all(plan: Array, k: int = 4) -> tuple[Plan, ...]:
    """Keep all hard maximum-weight decodes, comparing exact dyadic plan entries."""
    candidates = hard_plans(plan.shape[0], plan.shape[1], k)
    values = [
        sum((Fraction.from_float(float(plan[i, j])) for i, j in pairs), Fraction())
        for pairs in candidates
    ]
    best = max(values)
    return tuple(pairs for pairs, value in zip(candidates, values) if value == best)


def starts_for(cx: Array, cy: Array, p: Array, q: Array, mass: float, count: int) -> list[Array]:
    """Uniform + same-cost best hard + index-spaced hard starts, retaining duplicates."""
    atom = float(p[0])
    k = round(mass / atom)
    if not np.allclose(p, atom, rtol=0, atol=1e-15) or not np.allclose(q, atom):
        raise ValueError("This adapter requires equal known atom capacities.")
    candidates = hard_plans(len(p), len(q), k)
    scores = hard_scores(cx, cy, candidates)
    starts = [
        np.outer(p, q) * mass / (p.sum() * q.sum()),
        plan_matrix(candidates[int(np.argmin(scores))], len(p), len(q), atom),
    ]
    if count < 2:
        raise ValueError("At least two prescribed starts.")
    for index in np.linspace(0, len(candidates) - 1, count - 2, dtype=int):
        starts.append(plan_matrix(candidates[int(index)], len(p), len(q), atom))
    return starts


def solve_starts(
    cx: Array, cy: Array, p: Array, q: Array, mass: float, count: int
) -> list[dict[str, Any]]:
    """Run all fixed POT starts, keeping warnings, plans and independent scores.

    Iteration stopping is numerical; no global optimum or true recovery guarantee.
    Any infeasible/nonfinite returned plan raises instead of being projected.
    """
    ot = importlib.import_module("ot")
    if ot.__version__ != "0.9.6.post1":
        raise RuntimeError("Bound POT version unavailable.")
    records = []
    for index, initial in enumerate(starts_for(cx, cy, p, q, mass, count)):
        if not feasible(initial, p, q, mass):
            raise ValueError("Infeasible initial plan.")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plan, log = ot.gromov.partial_gromov_wasserstein(
                cx,
                cy,
                p,
                q,
                m=mass,
                G0=initial,
                loss_fun="square_loss",
                numItermax=1000,
                tol=1e-10,
                nb_dummies=1,
                symmetric=True,
                warn=True,
                log=True,
            )
        plan = np.asarray(plan, dtype=np.float64)
        if not feasible(plan, p, q, mass):
            raise ValueError("POT returned infeasible plan; no repair allowed.")
        score = objective(cx, cy, plan, mass)
        library = float(log["partial_gw_dist"]) / mass**2
        if not np.isclose(score, library, rtol=1e-8, atol=1e-10):
            raise ValueError("Independent objective disagrees with POT log.")
        records.append(
            {
                "start": index,
                "plan": plan.tolist(),
                "initial": initial.tolist(),
                "objective": score,
                "library_objective": library,
                "warnings": [str(item.message) for item in caught],
                "errors": [float(e) for e in log.get("err", [])],
                "termination": "library_returned; stopping trace saved, not global certificate",
            }
        )
    return records
