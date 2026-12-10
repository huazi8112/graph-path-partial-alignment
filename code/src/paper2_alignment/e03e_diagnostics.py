"""保存计划的四指标梯度、可行线段与独立LP诊断；不运行对齐算法。"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog  # type: ignore[import-untyped]

from .e03d_audit import direct_structure

FloatArray: TypeAlias = NDArray[np.float64]


def direct_structure_gradient(
    plan: FloatArray, source: FloatArray, target: FloatArray
) -> tuple[float, FloatArray]:
    """直接构造L_ikjl并分别对两个计划因子求导，独立于生产矩阵展开式。

    仅适合本轮10×10微型数组。允许有符号plan用于二次系数参照。
    """
    p = np.asarray(plan, dtype=np.float64)
    a, b = np.asarray(source), np.asarray(target)
    if p.ndim != 2 or a.shape != (len(p), len(p)) or b.shape != (p.shape[1], p.shape[1]):
        raise ValueError("Plan and relation shapes do not agree.")
    if not all(np.isfinite(value).all() for value in (p, a, b)):
        raise ValueError("Expected finite arrays.")
    loss = (a[:, :, None, None] - b[None, None, :, :]) ** 2
    value = float(np.sum(loss * p[:, None, :, None] * p[None, :, None, :]))
    gradient = np.einsum("ikjl,kl->ij", loss, p) + np.einsum("ikjl,ij->kl", loss, p)
    return value, gradient


def component_arrays(
    pair: dict[str, NDArray[Any]],
    relation: tuple[FloatArray, FloatArray] | None,
    config: dict[str, Any],
) -> dict[str, tuple[FloatArray, FloatArray, float]]:
    """返回加权几何、关系对称项及反对称项；权重含m²归一化。"""
    mass = float(pair["mass"])
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Positive fixed mass is required.")
    result = {
        "geometry": (
            pair["source_geometry"],
            pair["target_geometry"],
            config["geometry_weight"] / mass**2,
        )
    }
    if relation is not None:
        source, target = relation
        result["symmetric"] = (
            (source + source.T) / 2,
            (target + target.T) / 2,
            config["communication_weight"] / mass**2,
        )
        result["skew"] = (
            (source - source.T) / 2,
            (target - target.T) / 2,
            config["communication_weight"] / mass**2,
        )
    return result


def segment_coefficients(
    plan: FloatArray,
    reference: FloatArray,
    pair: dict[str, NDArray[Any]],
    relation: tuple[FloatArray, FloatArray] | None,
    config: dict[str, Any],
) -> tuple[dict[str, dict[str, float]], FloatArray]:
    """计算F(P+t(Q-P))的各项a+bt+ct²和P处独立梯度。

    可行性由调用方独立核验。端点可行时全段可行来自可行域凸性。
    """
    direction = reference - plan
    feature = pair["feature_cost"] / float(pair["mass"])
    parts = {
        "feature": {
            "a": float(np.sum(feature * plan)),
            "b": float(np.sum(feature * direction)),
            "c": 0.0,
        }
    }
    gradient = np.array(feature, copy=True)
    for name, (source, target, weight) in component_arrays(pair, relation, config).items():
        value, derivative = direct_structure_gradient(plan, source, target)
        parts[name] = {
            "a": weight * value,
            "b": float(weight * np.sum(derivative * direction)),
            "c": weight * direct_structure(direction, source, target),
        }
        gradient += weight * derivative
    for name in ("symmetric", "skew"):
        parts.setdefault(name, dict(a=0.0, b=0.0, c=0.0))
    parts["total"] = {key: sum(term[key] for term in parts.values()) for key in ("a", "b", "c")}
    return parts, gradient


def classify_segment(a: float, b: float, c: float, tolerance: float) -> dict[str, Any]:
    """解析线段极值与下降阈值；不把单条路径的障碍称为局部最优证明。"""
    if not np.isfinite([a, b, c, tolerance]).all() or tolerance <= 0:
        raise ValueError("Finite coefficients and positive tolerance are required.")
    delta = b + c
    peak_t = -b / (2 * c) if c < 0 else None
    has_peak = peak_t is not None and 0 < peak_t < 1
    maximum_t = peak_t if peak_t is not None and 0 < peak_t < 1 else (1.0 if delta > 0 else 0.0)
    height = max(0.0, b * maximum_t + c * maximum_t**2)
    crossing = -b / c if c != 0 else None
    crossing = float(crossing) if crossing is not None and 0 < crossing < 1 else None
    if delta < -tolerance:
        if b > tolerance and has_peak:
            category = "lower_reference_with_uphill_barrier"
        elif b < -tolerance:
            category = "lower_reference_first_order_descent"
        else:
            category = "lower_reference_near_flat_negative_curvature"
    elif delta > tolerance:
        category = "reference_has_higher_objective"
    else:
        category = "reference_objective_tied"
    return {
        "reference_minus_selected": delta,
        "path_category": category,
        "peak_t": peak_t if has_peak else None,
        "barrier_height": height,
        "below_selected_after_t": crossing if delta < -tolerance else None,
    }


def independent_fw_oracle(
    plan: FloatArray,
    gradient: FloatArray,
    source_mass: FloatArray,
    target_mass: FloatArray,
    mass: float,
    tolerance: float,
) -> dict[str, Any]:
    """用SciPy/HiGHS双单纯形独立解线性化子问题；不是新对齐实验。

    约束逐行构建：P>=0，行列容量上界及固定总质量；不调用POT。
    """
    n, m = plan.shape
    if gradient.shape != (n, m) or source_mass.shape != (n,) or target_mass.shape != (m,):
        raise ValueError("Independent LP dimensions do not agree.")
    if not all(np.isfinite(value).all() for value in (plan, gradient, source_mass, target_mass)):
        raise ValueError("Independent LP requires finite inputs.")
    capacity = np.zeros((n + m, n * m))
    for i in range(n):
        capacity[i, i * m : (i + 1) * m] = 1
    for j in range(m):
        capacity[n + j, j::m] = 1
    result = linprog(
        gradient.ravel(),
        A_ub=capacity,
        b_ub=np.concatenate((source_mass, target_mass)),
        A_eq=np.ones((1, n * m)),
        b_eq=np.array([mass]),
        bounds=(0, None),
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": tolerance,
            "dual_feasibility_tolerance": tolerance,
        },
    )
    if not result.success:
        raise RuntimeError("Independent HiGHS LP failed: " + str(result.message))
    oracle = np.asarray(result.x).reshape(n, m)
    raw_gap = float(np.sum(gradient * (plan - oracle)))
    return {
        "oracle_plan": oracle,
        "raw_gap": raw_gap,
        "gap": max(0.0, raw_gap),
        "linear_minimum": float(result.fun),
        "iterations": int(result.nit),
    }
