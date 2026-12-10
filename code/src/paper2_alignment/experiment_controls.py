"""E03固定对照与真值不可见的公共启动池。"""

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .relations import squared_distances

CONDITIONS = ("none", "directed", "symmetric", "shuffled", "neighborhood")
FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


def make_relation_controls(
    source: FloatArray,
    target: FloatArray,
    source_coordinates: FloatArray,
    target_coordinates: FloatArray,
    seed: int,
    bandwidth: float = 0.25,
) -> tuple[dict[str, tuple[FloatArray, FloatArray] | None], dict[str, IntArray]]:
    """节点置乱对同一矩阵的行列共同作用；A、B使用独立置乱。

    置乱保留权重及入/出强度的分布，不保留物理节点强度或边长。
    各条件保留原始尺度，不以真值或最佳评价结果选择缩放。
    """
    source, target = np.asarray(source), np.asarray(target)
    if bandwidth <= 0 or not np.isfinite(bandwidth):
        raise ValueError("Bandwidth must be positive and finite.")
    rng = np.random.default_rng(seed)
    source_order, target_order = rng.permutation(len(source)), rng.permutation(len(target))

    def neighborhood(coordinates: FloatArray) -> FloatArray:
        relation = np.exp(-squared_distances(coordinates) / (2 * bandwidth**2))
        np.fill_diagonal(relation, 0)
        return relation

    controls: dict[str, tuple[FloatArray, FloatArray] | None] = {
        "none": None,
        "directed": (source.copy(), target.copy()),
        "symmetric": ((source + source.T) / 2, (target + target.T) / 2),
        "shuffled": (
            source[np.ix_(source_order, source_order)],
            target[np.ix_(target_order, target_order)],
        ),
        "neighborhood": (neighborhood(source_coordinates), neighborhood(target_coordinates)),
    }
    permutations = {"source_order": source_order, "target_order": target_order}
    return controls, permutations


def relation_statistics(matrix: FloatArray) -> dict[str, float]:
    """报告尺度差异，避免将未匹配强度的对照解释为纯方向消融。"""
    norm = np.linalg.norm(matrix)
    return {
        "mean": float(np.mean(matrix)),
        "rms": float(np.sqrt(np.mean(matrix**2))),
        "asymmetry_ratio": float(np.linalg.norm(matrix - matrix.T) / norm) if norm else 0.0,
    }


def make_initial_plans(
    source_mass: ArrayLike, target_mass: ArrayLike, mass: float, seed: int, random_starts: int = 2
) -> dict[str, FloatArray]:
    """仅使用边际、质量和随机数；不接收身份、关系或表达数据。"""
    from ot.partial import partial_wasserstein  # type: ignore[import-untyped]

    a, b = np.asarray(source_mass, dtype=float), np.asarray(target_mass, dtype=float)
    if (
        a.ndim != 1
        or b.ndim != 1
        or not a.size
        or not b.size
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.min(a) < 0
        or np.min(b) < 0
        or not np.isfinite(mass)
        or mass <= 0
        or mass > min(a.sum(), b.sum()) + 1e-12
        or not isinstance(random_starts, int)
        or random_starts < 0
    ):
        raise ValueError("Invalid initial-plan margins, mass or start count.")
    plans = {"uniform": np.outer(a, b) * mass / (a.sum() * b.sum())}
    rng = np.random.default_rng(seed)
    for index in range(random_starts):
        # 正代价避免虚拟点在全零代价下的退化；启动不依赖任何待比较目标。
        cost = np.ascontiguousarray(1 + rng.random((len(a), len(b))))
        plan = partial_wasserstein(a, b, cost, m=mass, nb_dummies=1, numItermax=200000)
        plans["random_" + str(index + 1)] = plan
    return plans


def select_start(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """仅按本条件自身目标选可行输出；未收敛不会被隐藏。"""
    candidates = [
        record
        for record in records
        if record.get("feasible") and np.isfinite(record.get("objective", np.nan))
    ]
    return min(candidates, key=lambda record: record["objective"]) if candidates else None
