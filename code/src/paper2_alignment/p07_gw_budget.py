"""Explicit numerical-only inner EMD budget override; process-local, not thread safe."""

from __future__ import annotations

from contextlib import contextmanager
from math import fsum
from typing import Any, Callable, Iterator

import numpy as np
from numpy.typing import NDArray


def stable_gw_score(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    plan: NDArray[np.float64],
    mass: float,
) -> float:
    """Direct squared residual score /mass^2, diagnostic only, without a 4-D tensor.

    Rows/columns of plan follow source/target costs. Costs are squared distances;
    the returned loss has fourth-power distance units. Nonzero transport entries
    are paired in bounded row blocks, then summed with math.fsum. This can be
    expensive for dense plans; it does not alter the existing acceptance check.
    """
    if (
        cx.shape != (plan.shape[0], plan.shape[0])
        or cy.shape != (plan.shape[1], plan.shape[1])
        or not np.isfinite(mass)
        or mass <= 0
        or not all(np.isfinite(z).all() for z in (cx, cy, plan))
    ):
        raise ValueError("Finite compatible costs/plan and positive mass required.")
    i, j = np.nonzero(plan)
    weights = plan[i, j]
    if not len(weights):
        return 0.0
    block_size = max(1, min(64, (16 * 1024**2) // (24 * len(weights))))

    def row_sums() -> Iterator[float]:
        for first in range(0, len(weights), block_size):
            last = first + block_size
            residual = cx[i[first:last, None], i] - cy[j[first:last, None], j]
            terms = residual**2 * weights[first:last, None] * weights
            for row in terms:
                yield fsum(float(value) for value in row)

    return fsum(row_sums()) / mass**2


def recursive_stop_record(loss: list[float], budget: int, tolerance: float) -> dict[str, Any]:
    """Describe the unchanged POT stop predicates from its saved per-update loss list.

    This does not drive optimization or certify stationarity. POT appends an initial
    value and one value per update in the frozen implementation; zero final loss
    makes its relative-change expression undefined, exactly as in the solver.
    """
    updates = max(0, len(loss) - 1)
    record: dict[str, Any] = {
        "outer_updates": updates,
        "source": "DERIVED_FROM_SAVED_LOGS_AND_FROZEN_POT_CODE",
        "relative_stop_threshold": tolerance,
        "absolute_stop_threshold": 0.0,
        "outer_budget": budget,
        "stationarity_certified": False,
        "global_optimum_certified": False,
        "early_recursive_stagnation": False,
    }
    if len(loss) < 2 or not all(np.isfinite(value) for value in loss):
        return {**record, "reason": "STOP_UNRESOLVED"}
    absolute = abs(loss[-1] - loss[-2])
    relative = absolute / abs(loss[-1]) if loss[-1] != 0 else None
    reasons = []
    if updates >= budget:
        reasons.append("ITERATION_LIMIT")
    if relative is not None and relative < tolerance:
        reasons.append("RELATIVE_RECURSIVE_LOSS_STAGNATION")
    record.update(
        reason="_AND_".join(reasons) if reasons else "STOP_UNRESOLVED",
        absolute_last_change=absolute,
        relative_last_change=relative,
        early_recursive_stagnation=(
            updates <= 2 and loss[-1] == loss[-2] and loss[-1] != 0 and relative == 0
        ),
    )
    return record


@contextmanager
def inner_emd_budget(
    owner: Any, inner_iterations: int, record: Callable[[Any, Any, Any], None]
) -> Iterator[None]:
    """Replace only the EMD budget, record unchanged returns, and restore on exceptions.

    Parameters
    ----------
    owner : module or equivalent object
        Process-local POT optim namespace containing emd. No package file is changed.
    inner_iterations : int
        Explicit frozen positive inner budget; outer caller must still pass 1000.
    record : callable
        Receives actual positional arguments, keyword arguments, and original return.

    Notes
    -----
    Use only in a dedicated serial solver process. Returned plans are not certified.
    """
    if type(inner_iterations) is not int or inner_iterations <= 0:
        raise ValueError("Positive integer inner EMD budget required.")
    original = owner.emd

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        values = list(args)
        old = values[3] if len(values) > 3 else kwargs.get("numItermax", 100000)
        if old != 1000:
            raise ValueError("Unexpected outer-provided EMD budget; refuse silent override.")
        if len(values) > 3:
            values[3] = inner_iterations
        else:
            kwargs["numItermax"] = inner_iterations
        returned = original(*values, **kwargs)
        record(tuple(values), kwargs, returned)
        return returned

    owner.emd = wrapped
    try:
        yield
    finally:
        owner.emd = original
