"""二维观测锚边生成刚体候选；不读取身份、关系、潜在N或圆环角度网格。"""

from __future__ import annotations

import hashlib
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .mechanism_controls import make_mechanism_pair
from .relations import squared_distances

FloatArray: TypeAlias = NDArray[np.float64]


def trimmed_nearest_cost(costs: FloatArray, capacities: FloatArray, mass: float) -> FloatArray:
    """按容量累计最小近邻残差至m，供候选排序；不保证一对一对应。

    costs为(k,n)的各提案逐点最小残差，返回(k,)加权平均；正式计划仍需LP。
    """
    if (
        costs.ndim != 2
        or capacities.shape != (costs.shape[1],)
        or not np.isfinite(costs).all()
        or not np.isfinite(capacities).all()
        or np.min(capacities) < 0
        or not np.isfinite(mass)
        or mass <= 0
        or mass > capacities.sum() + 1e-12
    ):
        raise ValueError("Invalid nearest residuals, capacities or transported mass.")
    order = np.argsort(costs, axis=1, kind="stable")
    ordered = np.take_along_axis(costs, order, axis=1)
    weights = capacities[order]
    previous = np.cumsum(weights, axis=1) - weights
    used = np.minimum(weights, np.maximum(0, mass - previous))
    return np.sum(ordered * used, axis=1) / mass


def anchor_cost_candidates(
    source_coordinates: FloatArray,
    target_coordinates: FloatArray,
    source_mass: FloatArray,
    target_mass: FloatArray,
    mass: float,
    count: int,
    relative_edge_tolerance: float,
    max_edge_pairs: int,
) -> tuple[list[FloatArray], dict[str, Any]]:
    """观测边长度配对，枚举两种端点方向和反射，按截尾近邻残差排序。

    仅支持本轮2D小点集(每侧3至32点)，不学习缩放或非刚性变换。
    优先检查长度相近的至多max_edge_pairs对边；cost矩阵10位舍入只用于
    去重，实际LP使用未舍入值。候选不足显式失败，不按真值补齐。
    """
    xa, xb = np.asarray(source_coordinates), np.asarray(target_coordinates)
    a, b = np.asarray(source_mass), np.asarray(target_mass)
    for points, weights in ((xa, a), (xb, b)):
        if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 32:
            raise ValueError("Anchor pilot requires 3 to 32 two-dimensional points per side.")
        if weights.shape != (len(points),) or np.min(weights) < 0:
            raise ValueError("Capacities do not match coordinates or are negative.")
        if not np.isfinite(points).all() or not np.isfinite(weights).all():
            raise ValueError("Coordinates and capacities must be finite.")
    if (
        not np.isfinite(mass)
        or mass <= 0
        or mass > min(a.sum(), b.sum()) + 1e-12
        or count < 1
        or max_edge_pairs < 1
        or not 0 <= relative_edge_tolerance < 1
    ):
        raise ValueError("Invalid fixed mass or candidate settings.")
    edge_a, edge_b = (
        np.array(np.triu_indices(len(xa), 1)).T,
        np.array(np.triu_indices(len(xb), 1)).T,
    )
    va, vb = xa[edge_a[:, 1]] - xa[edge_a[:, 0]], xb[edge_b[:, 1]] - xb[edge_b[:, 0]]
    la, lb = np.linalg.norm(va, axis=1), np.linalg.norm(vb, axis=1)
    discrepancy = np.abs(la[:, None] - lb) / np.maximum(np.maximum(la[:, None], lb), 1e-12)
    mask = (discrepancy <= relative_edge_tolerance) & (la[:, None] > 1e-12) & (lb > 1e-12)
    pairs = np.argwhere(mask)
    if not len(pairs):
        raise ValueError("No compatible observed anchor edges.")
    ranking = np.argsort(discrepancy[pairs[:, 0], pairs[:, 1]], kind="stable")[:max_edge_pairs]
    pairs = pairs[ranking]
    ea, eb = edge_a[pairs[:, 0]], edge_b[pairs[:, 1]]
    u = va[pairs[:, 0]] / la[pairs[:, 0], None]
    v = vb[pairs[:, 1]] / lb[pairs[:, 1], None]
    source_basis = np.stack((u, np.column_stack((-u[:, 1], u[:, 0]))), axis=2)
    source_mid = (xa[ea[:, 0]] + xa[ea[:, 1]]) / 2
    target_mid = (xb[eb[:, 0]] + xb[eb[:, 1]]) / 2
    rotations, translations = [], []
    for orientation in (1, -1):
        for determinant in (1, -1):
            axis = orientation * v
            target_basis = np.stack(
                (axis, determinant * np.column_stack((-axis[:, 1], axis[:, 0]))), axis=2
            )
            rotation = target_basis @ source_basis.transpose(0, 2, 1)
            translation = target_mid - np.einsum("kd,ked->ke", source_mid, rotation)
            rotations.append(rotation)
            translations.append(translation)
    rotation_array, translation_array = np.concatenate(rotations), np.concatenate(translations)
    moved = np.einsum("nd,ked->kne", xa, rotation_array) + translation_array[:, None, :]
    costs = np.sum((moved[:, :, None, :] - xb[None, None, :, :]) ** 2, axis=3)
    proxy = trimmed_nearest_cost(costs.min(axis=2), a, mass)
    proxy += trimmed_nearest_cost(costs.min(axis=1), b, mass)
    order = np.argsort(proxy, kind="stable")
    selected: list[FloatArray] = []
    metadata: list[dict[str, Any]] = []
    seen = set()
    for index in order:
        fingerprint = hashlib.sha256(np.round(costs[index], 10).tobytes()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        selected.append(costs[index])
        metadata.append(
            {
                "proxy": float(proxy[index]),
                "rotation": rotation_array[index].tolist(),
                "translation": translation_array[index].tolist(),
            }
        )
        if len(selected) == count:
            break
    if len(selected) < count:
        raise ValueError(f"Only {len(selected)} distinct anchor costs; required {count}.")
    return selected, {
        "anchor_edge_pairs": len(pairs),
        "evaluated_rigid_proposals": len(costs),
        "selected_candidates": metadata,
        "prior": "2D rigid edge anchors; known mass; no IDs or ring grid",
    }


def anchor_initial_plans(
    source_coordinates: FloatArray,
    target_coordinates: FloatArray,
    source_mass: FloatArray,
    target_mass: FloatArray,
    mass: float,
    config: dict[str, Any],
) -> tuple[dict[str, FloatArray], dict[str, Any]]:
    """每个锚边候选用一次固定质量LP生成可行计划，不按身份分数筛选。"""
    from ot.partial import partial_wasserstein  # type: ignore[import-untyped]

    costs, info = anchor_cost_candidates(
        source_coordinates,
        target_coordinates,
        source_mass,
        target_mass,
        mass,
        config["candidate_count"],
        config["relative_edge_tolerance"],
        config["max_edge_pairs"],
    )
    plans = {
        f"anchor_{i + 1:03d}": partial_wasserstein(
            source_mass,
            target_mass,
            np.ascontiguousarray(1 + cost),
            m=mass,
            nb_dummies=1,
            numItermax=200000,
        )
        for i, cost in enumerate(costs)
    }
    return plans, {**info, "linear_oracle_calls": len(plans)}


def fresh_pair(
    seed: int, family: str, mode: str, config: dict[str, Any]
) -> dict[str, NDArray[Any]]:
    """新种子的规则圆环、无规则点云与相同点云剪切；只在模拟器中使用ID。

    点云关系在未变形坐标上构造，cloud与warped_cloud保持相同关系。
    regular到cloud同时改变几何和空间关系背景，是家族转移，不作单因素归因。
    """
    n = config["reference_count"]
    pair = make_mechanism_pair(
        seed,
        "conserved",
        n,
        config["potential_noise"],
        config["contrast"],
        config["relation_bandwidth"],
    )
    if family not in config["families"] or mode not in config["modes"]:
        raise ValueError("Unknown frozen family or relationship mode.")
    if family == "regular":
        angles = 2 * np.pi * np.arange(n) / n
        coordinates = np.column_stack((np.cos(angles), np.sin(angles)))
    else:
        coordinates = np.random.default_rng(seed + 80000).uniform(-1, 1, (n, 2))
    latent = np.random.default_rng(seed + 3000).uniform(-0.9, 0.9, n)
    independent = np.random.default_rng(seed + 4000).uniform(-0.9, 0.9, n)
    noise_rng = np.random.default_rng(seed + 5000)
    noise_a, noise_b = noise_rng.normal(0, config["potential_noise"], (2, n))
    ua = np.clip(latent + noise_a, -1, 1)
    ub = np.clip((independent if mode == "uninformative" else latent) + noise_b, -1, 1)
    if mode == "reversed":
        ub = -ub
    ia, ib = pair["source_ids"], pair["target_ids"]
    transformed = coordinates.copy()
    if family == "warped_cloud":
        transformed[:, 1] += config["warp_amplitude"] * np.sin(np.pi * transformed[:, 0])
    angle = config["target_rotation"]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xa, xb = coordinates[ia], transformed[ib] @ rotation.T
    scaffold = np.exp(-squared_distances(coordinates) / (2 * config["relation_bandwidth"] ** 2))

    def relation(indices: NDArray[np.int64], values: FloatArray) -> FloatArray:
        potential = values[indices]
        matrix = scaffold[np.ix_(indices, indices)] * (
            1 + config["contrast"] * (potential[:, None] - potential[None, :])
        )
        np.fill_diagonal(matrix, 0)
        return matrix

    pair.update(
        source_coordinates=xa,
        target_coordinates=xb,
        source_geometry=squared_distances(xa) / 4,
        target_geometry=squared_distances(xb) / 4,
        source_relation=relation(ia, ua),
        target_relation=relation(ib, ub),
    )
    return pair
