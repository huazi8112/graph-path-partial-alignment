"""完整有限硬匹配的观察量评分；不使用ID、不生成数据、不调用优化器。"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .finite_identifiability import assignments
from .masked_relations import masked_feature_pair
from .p04n4_benchmark import validate_observation

IndexArray: TypeAlias = NDArray[np.int64]
ArrayMap: TypeAlias = dict[str, NDArray[Any]]
HARD_METHODS = ("feature", "geometry", "feature_geometry", "full_fixed", "node_distribution")


def hard_assignments(n: int, k: int) -> tuple[IndexArray, IndexArray]:
    """枚举全部部分注入，并按排序后的边列表字典序固定顺序。

    返回两个(count,k)整数数组；n<=6，容量1/n，每计划恰有k条边。
    候选不依赖任何观测或标签，使用旧枚举接口但不使用其零特征评分。
    """
    choices = sorted(assignments(n, k), key=lambda item: tuple(zip(*item)))
    return np.array([s for s, _ in choices], dtype=np.int64), np.array(
        [t for _, t in choices], dtype=np.int64
    )


def enumerate_hard_objectives(observation: dict[str, Any], settings: dict[str, Any]) -> ArrayMap:
    """只接收固定观测/参数白名单，返回全硬集合的完整特征和结构分数。

    同一计划的质量为k/n；几何/有向关系按k*k个有序边平均。
    节点目标按该计划闭式消去加性偏移，与完整关系目标分别保存。
    Raises ValueError: 非等容量、非整数匹配数或超出n<=6范围。
    """
    validate_observation(observation, settings)
    n, q = observation["feature_cost"].shape
    count = float(observation["mass"]) * n
    k = int(round(count))
    if (
        n != q
        or not 1 <= k <= n <= 6
        or abs(count - k) > 1e-12
        or any(
            not np.allclose(observation[side + "_mass"], 1 / n, rtol=0, atol=1e-15)
            for side in ("source", "target")
        )
    ):
        raise ValueError("Finite audit requires n<=6, equal 1/n capacities and integer k.")
    source, target = hard_assignments(n, k)
    result: ArrayMap = {"sources": source, "targets": target}
    result["feature"] = observation["feature_cost"][source, target].mean(axis=1)
    for key in ("geometry", "relation"):
        left = observation["source_" + key][source[:, :, None], source[:, None, :]]
        right = observation["target_" + key][target[:, :, None], target[:, None, :]]
        result[key + "_raw"] = np.mean((left - right) ** 2, axis=(1, 2))
    result["geometry"] = settings["geometry_weight"] * result["geometry_raw"]
    result["relation"] = settings["communication_weight"] * result["relation_raw"]
    result["feature_geometry"] = result["feature"] + result["geometry"]
    result["full_fixed"] = result["feature_geometry"] + result["relation"]
    left, right = masked_feature_pair(
        observation["source_relation"],
        observation["target_relation"],
        observation["source_mask"],
        observation["target_mask"],
        settings["contrast"],
        "distribution",
    )
    difference = left[source] - right[target]
    centered = difference - difference.mean(axis=1, keepdims=True)
    result["node_raw"] = np.mean(centered**2, axis=(1, 2))
    result["node_distribution"] = (
        result["feature_geometry"] + settings["node_weight"] * result["node_raw"]
    )
    return result


def select_hard_minima(scores: ArrayMap, tolerance: float) -> dict[str, dict[str, Any]]:
    """实际浮点最小值用于选择；另报告min+tol数值近优集合，不称置信集合。"""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected nonnegative finite tolerance.")
    selected = {}
    for method in HARD_METHODS:
        values = scores[method]
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty finite score vector.")
        best = int(np.argmin(values))
        near = np.flatnonzero(values <= values[best] + tolerance)
        selected[method] = {
            "selected_index": best,
            "minimum": float(values[best]),
            "near_indices": near.tolist(),
            "near_count": len(near),
            "source_support_count": len(np.unique(scores["sources"][near], axis=0)),
            "target_support_count": len(
                np.unique(np.sort(scores["targets"][near], axis=1), axis=0)
            ),
        }
    return selected
