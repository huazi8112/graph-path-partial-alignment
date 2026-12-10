"""可复现的合成输入；身份真值仅交给评价器，不交给目标函数。"""

from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

from .relations import directed_kernel, squared_distances

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


class PartialPair(TypedDict):
    """Synthetic source/target arrays in their declared row order; mass is dimensionless."""

    source_ids: IntArray
    target_ids: IntArray
    source_coordinates: FloatArray
    target_coordinates: FloatArray
    source_features: FloatArray
    target_features: FloatArray
    feature_cost: FloatArray
    source_geometry: FloatArray
    target_geometry: FloatArray
    source_relation: FloatArray
    target_relation: FloatArray
    source_mass: FloatArray
    target_mass: FloatArray
    mass: float


def make_partial_pair(reference_count: int, seed: int) -> PartialPair:
    """参考点质量1/N，左右裁切后继承质量；使用可逆三角剪切。

    此例是纯模拟。关系由同一潜在信号生成，不能据此主张真实生物有效性。
    """
    rng = np.random.default_rng(seed)
    xy = rng.uniform(size=(reference_count, 2))
    source_ids = np.flatnonzero(xy[:, 0] < 0.85)
    target_ids = np.flatnonzero(xy[:, 0] > 0.15)
    if len(np.intersect1d(source_ids, target_ids)) == 0:
        raise ValueError("Simulation has no shared points.")
    target_ids = rng.permutation(target_ids)
    transformed = xy.copy()
    transformed[:, 1] += 0.12 * np.sin(2 * np.pi * xy[:, 0])
    features = np.column_stack(
        [
            xy[:, 0],
            np.cos(2 * np.pi * xy[:, 1]),
            np.sin(2 * np.pi * xy[:, 0]) * np.cos(np.pi * xy[:, 1]),
        ]
    )
    sender = 0.2 + np.exp(-((xy - [0.3, 0.65]) ** 2).sum(1) / 0.08)
    receiver = 0.2 + np.exp(-((xy - [0.7, 0.35]) ** 2).sum(1) / 0.12)
    source_xy, target_xy = xy[source_ids], transformed[target_ids]
    source_features = features[source_ids] + rng.normal(0, 0.025, (len(source_ids), 3))
    target_features = features[target_ids] + rng.normal(0, 0.025, (len(target_ids), 3))
    # 坐标生成在单位方形；几何平方距离按固定参考尺度2缩放。
    return {
        "source_ids": source_ids,
        "target_ids": target_ids,
        "source_coordinates": source_xy,
        "target_coordinates": target_xy,
        "source_features": source_features,
        "target_features": target_features,
        "feature_cost": squared_distances(source_features, target_features) / 12,
        "source_geometry": squared_distances(source_xy) / 2,
        "target_geometry": squared_distances(target_xy) / 2,
        "source_relation": directed_kernel(source_xy, sender[source_ids], receiver[source_ids]),
        "target_relation": directed_kernel(target_xy, sender[target_ids], receiver[target_ids]),
        "source_mass": np.full(len(source_ids), 1 / reference_count),
        "target_mass": np.full(len(target_ids), 1 / reference_count),
        "mass": len(np.intersect1d(source_ids, target_ids)) / reference_count,
    }


def make_symmetry_case(
    seed: int, count: int = 24
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, dict[str, IntArray]]:
    """四个候选对齐的理想化消歧案例，不等同于软耦合恢复实验。"""
    if count < 8 or count % 2:
        raise ValueError("Symmetry case requires an even count >= 8.")
    rng = np.random.default_rng(seed)
    angles = np.arange(count) * 2 * np.pi / count
    coordinates = np.column_stack([np.cos(angles), np.sin(angles)])
    geometry = squared_distances(coordinates) / 4
    relation = directed_kernel(
        coordinates, rng.uniform(0.2, 1, count), rng.uniform(0.2, 1, count), bandwidth=0.6
    )
    # B中的关系由真值置换继承，特意隔离“额外关系”的辨识作用。
    order = rng.permutation(count)
    inverse = np.argsort(order)
    indices = np.arange(count)
    candidates = {
        "identity": inverse,
        "reflection": inverse[(-indices) % count],
        "half_rotation": inverse[(indices + count // 2) % count],
        "reflected_half_rotation": inverse[(-indices + count // 2) % count],
    }
    return (
        geometry,
        geometry[np.ix_(order, order)],
        relation,
        relation[np.ix_(order, order)],
        candidates,
    )
