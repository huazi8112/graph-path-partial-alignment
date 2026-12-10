"""固定掩码、全局覆盖尺度下的部分网络结构损失。"""

from __future__ import annotations

import numpy as np

from .masked_relations import BoolArray, FloatArray, validate_mask
from .objective import AlignmentObjective


def _factors(
    source: FloatArray, target: FloatArray, source_mask: BoolArray, target_mask: BoolArray
) -> tuple[FloatArray, ...]:
    validate_mask(source, source_mask)
    validate_mask(target, target_mask)
    left = source_mask.astype(np.float64)
    right = target_mask.astype(np.float64)
    a = np.where(source_mask, source, 0.0)
    b = np.where(target_mask, target, 0.0)
    return left, right, left * a * a, right * b * b, left * a, right * b


def _value_gradient(plan: FloatArray, factors: tuple[FloatArray, ...]) -> tuple[float, FloatArray]:
    left, right, left2, right2, a, b = factors
    if plan.shape != (len(left), len(right)) or not np.isfinite(plan).all():
        raise ValueError("Plan must be finite and aligned with both networks.")
    forward = left2 @ plan @ right.T + left @ plan @ right2.T - 2 * a @ plan @ b.T
    backward = left2.T @ plan @ right + left.T @ plan @ right2 - 2 * a.T @ plan @ b
    return float(np.sum(plan * forward)), forward + backward


def masked_structure_value_gradient(
    plan: FloatArray,
    source: FloatArray,
    target: FloatArray,
    source_mask: BoolArray,
    target_mask: BoolArray,
) -> tuple[float, FloatArray]:
    """排除未观测项，返回未除质量和覆盖率的值及完整有向梯度。"""
    return _value_gradient(plan, _factors(source, target, source_mask, target_mask))


class MaskedAlignmentObjective:
    """base + w*G_mask/(m²*rho)，rho为固定观测覆盖率乘积。"""

    def __init__(
        self,
        base: AlignmentObjective,
        source: FloatArray,
        target: FloatArray,
        source_mask: BoolArray,
        target_mask: BoolArray,
        weight: float,
    ) -> None:
        validate_mask(source, source_mask)
        validate_mask(target, target_mask)
        if (
            base.feature_cost.shape != (len(source), len(target))
            or not np.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("Invalid relation dimensions or weight.")
        self.base = base
        self.feature_cost = base.feature_cost
        self.mass = float(base.mass)
        self.source = source
        self.target = target
        self.source_mask = source_mask
        self.target_mask = target_mask
        self.weight = float(weight)
        self.rho = float(source_mask.mean() * target_mask.mean())
        self.factors = _factors(source, target, source_mask, target_mask)

    def evaluate(self, plan: FloatArray) -> tuple[float, FloatArray, dict[str, float]]:
        """已观测边结构值及完整有向梯度；rho不依赖计划。"""
        base, gradient, parts = self.base.evaluate(plan)
        value, derivative = _value_gradient(plan, self.factors)
        scale = self.weight / (self.mass**2 * self.rho)
        return (
            base + scale * value,
            gradient + scale * derivative,
            {**parts, "observed_relation": scale * value},
        )
