"""独立评分：不根据已知ID修改预测，不把未匹配误差填零。"""

from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def score_identity(
    plan: FloatArray,
    source_ids: ArrayLike,
    target_ids: ArrayLike,
    source_mass: FloatArray,
    target_mass: FloatArray,
) -> dict[str, float | None]:
    """Score a synthetic plan without changing its entries or row/column order.

    IDs correspond to plan rows/columns and capacities have the same lengths.
    When nonshared nodes exist, their combined capacity must be positive, as in
    the fixed 1/N simulation. Zero denominator ratios are otherwise undefined.
    """
    source_ids, target_ids = np.asarray(source_ids), np.asarray(target_ids)
    rows, columns = plan.sum(1), plan.sum(0)
    matched = source_ids[:, None] == target_ids[None, :]
    shared_source = np.isin(source_ids, target_ids)
    shared_target = np.isin(target_ids, source_ids)

    def ratio(
        numerator: float | np.floating[Any], denominator: float | np.floating[Any]
    ) -> float | None:
        return float(numerator / denominator) if denominator > 0 else None

    return {
        "transported_mass": float(plan.sum()),
        "correct_identity_mass_fraction": ratio(plan[matched].sum(), plan.sum()),
        "source_shared_mass_recall": ratio(
            rows[shared_source].sum(), source_mass[shared_source].sum()
        ),
        "target_shared_mass_recall": ratio(
            columns[shared_target].sum(), target_mass[shared_target].sum()
        ),
        "source_nonshared_mass_rejection": (
            1 - cast(float, ratio(rows[~shared_source].sum(), source_mass[~shared_source].sum()))
            if np.any(~shared_source)
            else None
        ),
        "target_nonshared_mass_rejection": (
            1 - cast(float, ratio(columns[~shared_target].sum(), target_mass[~shared_target].sum()))
            if np.any(~shared_target)
            else None
        ),
    }
