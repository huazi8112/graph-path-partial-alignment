"""固定质量部分OT的条件梯度原型；线性子问题调用本机POT。"""

from __future__ import annotations

import time
from typing import Protocol, TypeAlias, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]


class PartialObjective(Protocol):
    """Fixed-mass objective interface; rows/columns follow its feature-cost order."""

    mass: float
    feature_cost: FloatArray

    def evaluate(self, plan: FloatArray) -> tuple[float, FloatArray, dict[str, float]]:
        """Return scalar loss, matrix gradient and named contributions."""
        ...


class IterationRecord(TypedDict, total=False):
    """Per-iteration objective/gap; step is absent when stopping before line search."""

    iteration: int
    objective: float
    fw_gap: float
    parts: dict[str, float]
    step: float


class SolverSummary(TypedDict):
    """Numerical termination and feasibility diagnostics; no global-optimality claim."""

    status: str
    converged: bool
    feasible: bool
    residuals: dict[str, float]
    objective: float
    parts: dict[str, float]
    history: list[IterationRecord]
    seconds: float


class SolverResult(SolverSummary, total=False):
    """Returned plan is present initially; clients may pop it before JSON serialization."""

    plan: FloatArray


def feasibility(
    plan: FloatArray, source_mass: FloatArray, target_mass: FloatArray, mass: float | FloatArray
) -> dict[str, float]:
    """Residuals for nonempty(n,m)plan, length-n/m capacities and transported mass."""
    return {
        "negative": float(max(0.0, -float(np.min(plan)))),
        "row_capacity": float(max(0.0, np.max(plan.sum(1) - source_mass))),
        "column_capacity": float(max(0.0, np.max(plan.sum(0) - target_mass))),
        "mass": float(abs(plan.sum() - mass)),
    }


def solve_partial(
    objective: PartialObjective,
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-7,
    feasibility_tolerance: float = 1e-7,
    time_budget_seconds: float = 60,
    initial_plan: ArrayLike | None = None,
) -> SolverResult:
    """精确二次线搜索；非凸目标不保证全局最优。

    时间预算在外迭代之间检查，不能中断正在执行的单个线性子问题。
    返回值明确区分可行、收敛、预算耗尽与迭代上限。
    """
    from ot.partial import partial_wasserstein  # type: ignore[import-untyped]

    a, b = np.asarray(source_mass, dtype=float), np.asarray(target_mass, dtype=float)
    mass = objective.mass
    if a.shape != (objective.feature_cost.shape[0],) or b.shape != (
        objective.feature_cost.shape[1],
    ):
        raise ValueError("Marginal shapes do not match objective.")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.min(a) < 0 or np.min(b) < 0:
        raise ValueError("Capacities must be finite and nonnegative.")
    if mass > min(a.sum(), b.sum()) + 1e-12 or min(a.sum(), b.sum()) <= 0:
        raise ValueError("Requested mass exceeds marginal capacity.")
    if (
        max_iterations < 1
        or tolerance <= 0
        or feasibility_tolerance <= 0
        or time_budget_seconds <= 0
    ):
        raise ValueError("Iteration limit, tolerances and budget must be positive.")
    plan = (
        np.outer(a, b) * mass / (a.sum() * b.sum())
        if initial_plan is None
        else np.array(initial_plan, dtype=float, copy=True)
    )
    if plan.shape != objective.feature_cost.shape or not np.isfinite(plan).all():
        raise ValueError("Invalid initial plan.")
    if max(feasibility(plan, a, b, mass).values()) > feasibility_tolerance:
        raise ValueError("Initial plan is infeasible.")
    history: list[IterationRecord]
    start, history, status = time.perf_counter(), [], "iteration_limit"
    for iteration in range(max_iterations):
        if time.perf_counter() - start > time_budget_seconds:
            status = "time_budget"
            break
        value, gradient, parts = objective.evaluate(plan)
        # 固定总质量下加常数不改变最优解；正偏移避免全零代价使虚拟点罚项退化。
        cost = np.ascontiguousarray(gradient - gradient.min() + 1.0)
        candidate = partial_wasserstein(a, b, cost, m=mass, nb_dummies=1, numItermax=200000)
        if (
            not np.isfinite(candidate).all()
            or max(feasibility(candidate, a, b, mass).values()) > feasibility_tolerance
        ):
            raise RuntimeError("Linear oracle returned an invalid or infeasible plan.")
        direction = candidate - plan
        slope = float(np.sum(gradient * direction))
        gap = max(0.0, -slope)
        record: IterationRecord = {
            "iteration": iteration,
            "objective": value,
            "fw_gap": gap,
            "parts": parts,
        }
        if gap <= tolerance * max(1.0, abs(value)):
            history.append(record)
            status = "converged_fw_gap"
            break
        endpoint = objective.evaluate(candidate)[0]
        curvature = endpoint - value - slope
        choices = [0.0, 1.0]
        if curvature > 0:
            choices.append(float(np.clip(-slope / (2 * curvature), 0, 1)))
        step = min(choices, key=lambda s: value + s * slope + s * s * curvature)
        record["step"] = step
        history.append(record)
        if step == 0:
            status = "line_search_stalled"
            break
        plan = plan + step * direction
    value, _, parts = objective.evaluate(plan)
    residuals = feasibility(plan, a, b, mass)
    return {
        "plan": plan,
        "status": status,
        "converged": status == "converged_fw_gap",
        "feasible": max(residuals.values()) <= feasibility_tolerance,
        "residuals": residuals,
        "objective": value,
        "parts": parts,
        "history": history,
        "seconds": time.perf_counter() - start,
    }
