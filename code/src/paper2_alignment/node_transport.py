"""节点属性的规范平移消去目标及官方PASTE2交替基线。"""

from __future__ import annotations

import time
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .e03g_controls import official_scaling
from .objective import AlignmentObjective

FloatArray: TypeAlias = NDArray[np.float64]


class NodeAttributeObjective:
    """F_base + w/m * min_delta sum P_ij ||f_i-g_j-delta||²/d。

    部分观测造成的跨侧加性规范由当前计划的加权偏移估计，不用真实ID。
    固定总质量的可行线段上仍是二次目标；不增加/修改项目FW内核。
    """

    def __init__(
        self, base: AlignmentObjective, source: FloatArray, target: FloatArray, weight: float
    ) -> None:
        if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
            raise ValueError("Node features must have the same feature dimension.")
        if not source.shape[1] or (len(source), len(target)) != base.feature_cost.shape:
            raise ValueError("Node features and transport dimensions differ.")
        if (
            not np.isfinite(source).all()
            or not np.isfinite(target).all()
            or not np.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("Expected finite features and nonnegative weight.")
        self.base = base
        self.mass = float(base.mass)
        self.feature_cost = base.feature_cost
        self.difference = source[:, None, :] - target[None, :, :]
        self.weight = float(weight)

    def offset(self, plan: FloatArray) -> FloatArray:
        """返回属性各维的加权规范平移；计划必须有正总质量。"""
        total = float(np.sum(plan))
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Positive finite plan mass is required.")
        return np.einsum("ij,ijd->d", plan, self.difference) / total

    def node_cost(self, offset: FloatArray) -> FloatArray:
        """固定平移时的逐点平均平方属性差，shape为(n_source,n_target)。"""
        return np.mean((self.difference - offset) ** 2, axis=2)

    def evaluate(self, plan: FloatArray) -> tuple[float, FloatArray, dict[str, float]]:
        """按包络公式返回值与梯度，保留base的几何/特征部分。"""
        value, gradient, parts = self.base.evaluate(plan)
        cost = self.node_cost(self.offset(plan))
        node = float(self.weight * np.sum(plan * cost) / self.mass)
        return value + node, gradient + self.weight * cost / self.mass, {**parts, "node": node}


def solve_node_paste2(
    objective: NodeAttributeObjective,
    a: FloatArray,
    b: FloatArray,
    initial: FloatArray,
    official: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    """交替平移闭式更新与原始官方部分FGW；不改写官方源码。

    至多10轮、每轮10个官方外迭代，上界100个EMD子问题，与本轮FW上界相同。
    这属于PASTE2适配基线，不应写成作者原文默认方法或全局最优线性OT。
    """
    alpha, scale = official_scaling(objective.mass, config["geometry_weight"])
    began = time.perf_counter()
    plan = initial.copy()
    history = []
    status = "alternation_limit"
    base = objective.base
    for _ in range(config["node_rounds"]):
        if time.perf_counter() - began > config["time_budget_seconds"]:
            status = "time_budget"
            break
        offset = objective.offset(plan)
        cost = objective.feature_cost + objective.weight * objective.node_cost(offset)
        previous = objective.evaluate(plan)[0]
        result, log = official.partial_fused_gromov_wasserstein(
            cost,
            base.relations[0][1],
            base.relations[0][2],
            a,
            b,
            alpha,
            m=objective.mass,
            G0=plan,
            log=True,
            verbose=False,
            armijo=False,
            numItermax=config["node_inner_iterations"],
            stopThr=1e-9,
            stopThr2=1e-9,
        )
        fixed_value = base.evaluate(result)[0] + objective.weight * float(
            np.sum(result * objective.node_cost(offset)) / objective.mass
        )
        if abs(fixed_value - scale * float(log["partial_fgw_cost"])) > config["audit_tolerance"]:
            raise RuntimeError("Official node-cost objective binding failed.")
        value = objective.evaluate(result)[0]
        if value > fixed_value + config["audit_tolerance"]:
            raise RuntimeError("Closed-form gauge update increased its own objective.")
        history.append(
            {
                "profile_objective": value,
                "fixed_objective": fixed_value,
                "offset": offset.tolist(),
                "official_loss": [float(x) for x in log["loss"]],
            }
        )
        plan = result
        if abs(previous - value) <= 1e-9 * max(1, abs(previous)):
            status = "objective_change"
            break
    return {
        "plan": plan,
        "objective": objective.evaluate(plan)[0],
        "history": history,
        "status": status,
        "seconds": time.perf_counter() - began,
    }
