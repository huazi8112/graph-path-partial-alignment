"""多关系平方差目标：支持非对称关系，不显式分配四阶张量。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]
RelationInput: TypeAlias = tuple[str, ArrayLike, ArrayLike, float]


def structure_value_gradient(
    plan: FloatArray, source: FloatArray, target: FloatArray
) -> tuple[float, FloatArray]:
    """计算 sum_ikjl (A_ik-B_jl)^2 P_ij P_kl 及完整有向梯度。

    该代数表达也适用于带符号的搜索方向，供二次线搜索和数值测试使用。
    plan形状为(n,m)，source和target分别为(n,n)、(m,m)有向关系矩阵。
    """
    rows, columns = plan.sum(axis=1), plan.sum(axis=0)
    source_square, target_square = source**2, target**2
    cross = source @ plan @ target.T
    value = (
        rows @ source_square @ rows + columns @ target_square @ columns - 2 * np.sum(plan * cross)
    )
    gradient = ((source_square + source_square.T) @ rows)[:, None]
    gradient = gradient + ((target_square + target_square.T) @ columns)[None, :]
    gradient = gradient - 2 * (cross + source.T @ plan @ target)
    return float(value), gradient


class AlignmentObjective:
    """固定质量、无熵正则的探索目标；尚不包含未知质量或连续映射。"""

    def __init__(
        self, feature_cost: ArrayLike, relations: Iterable[RelationInput], mass: float
    ) -> None:
        """Bind finite(n,m)costs, relation triples and a positive fixed transported mass."""
        self.feature_cost = np.asarray(feature_cost, dtype=np.float64)
        self.mass = float(mass)
        self.relations: list[tuple[str, FloatArray, FloatArray, float]] = []
        if self.feature_cost.ndim != 2 or not all(self.feature_cost.shape):
            raise ValueError("feature_cost must be a nonempty matrix.")
        if not np.isfinite(self.feature_cost).all() or self.mass <= 0 or not np.isfinite(self.mass):
            raise ValueError("Finite costs and positive finite mass are required.")
        n, m = self.feature_cost.shape
        for name, source, target, weight in relations:
            source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
            if source.shape != (n, n) or target.shape != (m, m):
                raise ValueError("Relation shapes do not match feature_cost.")
            if not np.isfinite(source).all() or not np.isfinite(target).all():
                raise ValueError("Relations must be finite.")
            if weight < 0 or not np.isfinite(weight):
                raise ValueError("Relation weights must be finite and nonnegative.")
            self.relations.append((name, source, target, float(weight)))

    def evaluate(self, plan: ArrayLike) -> tuple[float, FloatArray, dict[str, float]]:
        """Return loss, (n,m) gradient and named terms; feasibility is checked by solver."""
        plan = np.asarray(plan, dtype=np.float64)
        if plan.shape != self.feature_cost.shape or not np.isfinite(plan).all():
            raise ValueError("Invalid plan shape or values.")
        feature = float(np.sum(self.feature_cost * plan) / self.mass)
        parts, gradient = {"feature": feature}, self.feature_cost / self.mass
        for name, source, target, weight in self.relations:
            value, derivative = structure_value_gradient(plan, source, target)
            parts[name] = weight * value / self.mass**2
            gradient = gradient + weight * derivative / self.mass**2
        return float(sum(parts.values())), gradient, parts
