"""非圆形近似歧义、观测噪声及配对关系控制；只生成小型合成数据。"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from .experiment_controls import make_relation_controls
from .objective import AlignmentObjective

FloatArray: TypeAlias = NDArray[np.float64]
ArrayMap: TypeAlias = dict[str, NDArray[Any]]


def joint_off_diagonal_rms(source: FloatArray, target: FloatArray) -> float:
    """两侧非对角元素共同RMS；不使用评价ID或按结果选择尺度。"""
    for matrix in (source, target):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2:
            raise ValueError("Expected square matrices of order at least two.")
    count = source.size - len(source) + target.size - len(target)
    total = np.sum(source**2) - np.trace(source**2)
    total += np.sum(target**2) - np.trace(target**2)
    value = float(np.sqrt(total / count))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Expected nonzero finite off-diagonal matrices.")
    return value


def make_difficult_pair(seed: int, geometry: str, mode: str, config: dict[str, Any]) -> ArrayMap:
    """每侧n点，交集k点；质量k/n，行列容量1/n。

    ambiguous母体由随机左叶及其镜像组成，非圆形；irregular为无规则点云。
    坐标与特征分别受独立高斯观测噪声。目标另有固定剪切和刚体变换。
    K基于潜在几何及随机节点势，是可控合成关系，不是真实LR测量。
    ID只在模拟构造及评价中使用，初始化/目标函数不读取它。
    """
    n, shared = int(config["observed_count"]), int(config["shared_count"])
    total = 2 * n - shared
    if not 3 <= n <= 32 or not 0 < shared < n or total % 2:
        raise ValueError("Expected 3..32 observations, partial overlap and even mother size.")
    if geometry not in ("ambiguous", "irregular") or mode not in (
        "conserved",
        "uninformative",
        "reversed",
    ):
        raise ValueError("Unknown geometry or relation mode.")
    rng = np.random.default_rng(seed)
    if geometry == "ambiguous":
        left = np.column_stack(
            (rng.uniform(-1.4, -0.3, total // 2), rng.uniform(-0.9, 0.9, total // 2))
        )
        latent_coordinates = np.concatenate((left, left * np.array([-1, 1])))
    else:
        latent_coordinates = rng.uniform([-1.4, -0.9], [1.4, 0.9], (total, 2))
    removal = np.random.default_rng(seed + 1000).permutation(total)
    removed = n - shared
    source_ids = np.setdiff1d(np.arange(total), removal[:removed])
    target_ids = np.setdiff1d(np.arange(total), removal[removed : 2 * removed])
    source_ids = rng.permutation(source_ids)
    target_ids = rng.permutation(target_ids)
    observed = np.random.default_rng(seed + 2000)
    xa = latent_coordinates + observed.normal(0, config["coordinate_noise"], (total, 2))
    xb = latent_coordinates.copy()
    xb[:, 0] += config["warp_amplitude"] * np.sin(np.pi * xb[:, 1])
    xb += observed.normal(0, config["coordinate_noise"], (total, 2))
    angle = config["target_rotation"]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xa, xb = xa[source_ids], xb[target_ids] @ rotation.T + np.array([0.3, -0.2])
    x, y = latent_coordinates.T
    features = np.column_stack((np.abs(x), y, x**2 + y**2, np.cos(2 * y)))
    features += np.array([0.5, 1.5, 0.5, 1.5])
    feature_rng = np.random.default_rng(seed + 3000)
    fa = features + feature_rng.normal(0, config["feature_noise"], features.shape)
    fb = features + feature_rng.normal(0, config["feature_noise"], features.shape)
    fa, fb = fa[source_ids], fb[target_ids]
    potential_rng = np.random.default_rng(seed + 4000)
    latent = potential_rng.uniform(-0.9, 0.9, total)
    independent = potential_rng.uniform(-0.9, 0.9, total)
    noise_a, noise_b = potential_rng.normal(0, config["potential_noise"], (2, total))
    ua, ub = np.clip(latent + noise_a, -1, 1), np.clip(latent + noise_b, -1, 1)
    if mode == "uninformative":
        ub = np.clip(independent + noise_b, -1, 1)
    elif mode == "reversed":
        ub = -ub
    scaffold = np.exp(
        -cdist(latent_coordinates, latent_coordinates) ** 2
        / (2 * config["relation_bandwidth"] ** 2)
    )

    def relation(indices: NDArray[np.int64], potential: FloatArray) -> FloatArray:
        values = potential[indices]
        result = scaffold[np.ix_(indices, indices)] * (
            1 + config["contrast"] * (values[:, None] - values[None, :])
        )
        np.fill_diagonal(result, 0)
        return result

    ka, kb = relation(source_ids, ua), relation(target_ids, ub)
    relation_scale = joint_off_diagonal_rms((ka + ka.T) / 2, (kb + kb.T) / 2)
    da, db = cdist(xa, xa), cdist(xb, xb)
    geometry_scale = joint_off_diagonal_rms(da, db)
    return {
        "source_ids": source_ids,
        "target_ids": target_ids,
        "source_coordinates": xa,
        "target_coordinates": xb,
        "source_features": fa,
        "target_features": fb,
        "feature_cost": cdist(fa, fb) / np.sqrt(features.shape[1]),
        "source_geometry": da / geometry_scale,
        "target_geometry": db / geometry_scale,
        "source_relation": ka / relation_scale,
        "target_relation": kb / relation_scale,
        "source_mass": np.full(n, 1 / n),
        "target_mass": np.full(n, 1 / n),
        "mass": np.array(shared / n),
        "geometry_scale": np.array(geometry_scale),
        "relation_scale": np.array(relation_scale),
    }


def difficult_relations(
    pair: ArrayMap, seed: int, config: dict[str, Any]
) -> dict[str, tuple[FloatArray, FloatArray] | None]:
    """关系打乱只置换节点，邻域控制共同RMS；所有缩放不读取真值。"""
    controls, _ = make_relation_controls(
        pair["source_relation"],
        pair["target_relation"],
        pair["source_coordinates"],
        pair["target_coordinates"],
        seed + 5000,
        config["relation_bandwidth"],
    )
    neighborhood = controls["neighborhood"]
    assert neighborhood is not None
    left, right = neighborhood
    scale = joint_off_diagonal_rms(left, right)
    controls["neighborhood"] = (left / scale, right / scale)
    controls["official_paste2"] = None
    return controls


def difficult_objective(
    pair: ArrayMap, relation: tuple[FloatArray, FloatArray] | None, config: dict[str, Any]
) -> AlignmentObjective:
    """特征/m+几何/m²+可选关系/m²；与既有FW数学内核相同。"""
    terms = [
        ("geometry", pair["source_geometry"], pair["target_geometry"], config["geometry_weight"])
    ]
    if relation is not None:
        terms.append(("communication", *relation, config["communication_weight"]))
    return AlignmentObjective(pair["feature_cost"], terms, float(pair["mass"]))


def official_scaling(mass: float, geometry_weight: float) -> tuple[float, float]:
    """令F_none=scale*J_PASTE2；alpha=lambda_g/(m+lambda_g)。

    这里只绑定目标与容量，官方只接受对称距离，不将有向K塞入官方API。
    """
    if not 0 < mass <= 1 or geometry_weight <= 0:
        raise ValueError("Expected normalized partial mass and positive geometry weight.")
    return geometry_weight / (mass + geometry_weight), (mass + geometry_weight) / mass**2
