"""带显式观测掩码的连通图关系分解与节点属性。"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]

FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]


def validate_mask(matrix: FloatArray, mask: BoolArray) -> None:
    """要求方阵、双向成对观测、已知对角和连通图；缺失值不读取。"""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 3:
        raise ValueError("Expected a square relation with at least three observations.")
    if mask.shape != matrix.shape or mask.dtype != np.bool_:
        raise ValueError("Expected a Boolean mask with matching dimensions.")
    if not np.array_equal(mask, mask.T) or not np.diag(mask).all():
        raise ValueError("Expected paired directional observations and observed diagonal.")
    if not np.isfinite(matrix[mask]).all():
        raise ValueError("Observed entries must be finite.")
    adjacency = mask.copy()
    np.fill_diagonal(adjacency, False)
    if connected_components(csr_matrix(adjacency), directed=False, return_labels=False) != 1:
        raise ValueError("Observed graph must be connected.")


def masked_decomposition(
    matrix: FloatArray, mask: BoolArray, contrast: float
) -> dict[str, FloatArray]:
    """在已观测无权连通图上解零均值拉普拉斯势；缺失边由mask排除。"""
    validate_mask(matrix, mask)
    if not np.isfinite(contrast) or contrast <= 0:
        raise ValueError("Positive finite contrast required.")
    n = len(matrix)
    known = np.where(mask, matrix, 0.0)
    symmetric = (known + known.T) / 2
    edges = mask.copy()
    np.fill_diagonal(edges, False)
    if np.any(symmetric[edges] <= 0):
        raise ValueError("Observed symmetric edge strengths must be positive.")
    delta = np.divide(
        (known - known.T) / 2, contrast * symmetric, out=np.zeros_like(known), where=edges
    )
    adjacency = edges.astype(np.float64)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    potential = np.linalg.solve(laplacian + np.ones((n, n)) / n, delta.sum(axis=1))
    gradient = np.where(edges, potential[:, None] - potential[None, :], 0.0)
    residual = np.where(edges, delta - gradient, 0.0)
    return {
        "symmetric": symmetric,
        "delta": delta,
        "potential": potential,
        "gradient": gradient,
        "residual": residual,
    }


def masked_component(matrix: FloatArray, mask: BoolArray, contrast: float, kind: str) -> FloatArray:
    """保留已观测对称部分并重建势差/循环；缺失处返回NaN。"""
    if kind not in ("gradient", "residual", "symmetric"):
        raise ValueError("Unknown observed component.")
    parts = masked_decomposition(matrix, mask, contrast)
    direction = np.zeros_like(matrix) if kind == "symmetric" else parts[kind]
    return np.where(mask, parts["symmetric"] * (1 + contrast * direction), np.nan)


def masked_features(matrix: FloatArray, mask: BoolArray, contrast: float, kind: str) -> FloatArray:
    """返回观测边节点势、入出强度/RMS及分位数，缺失值不计入分母。"""
    if kind not in ("potential", "strength", "combined", "distribution"):
        raise ValueError("Unknown node descriptor.")
    parts = masked_decomposition(matrix, mask, contrast)
    known = np.where(mask, matrix, 0.0)
    count = mask.sum(axis=1)
    potential = parts["potential"][:, None]
    strength = np.column_stack(
        (
            known.sum(axis=1) / count,
            known.sum(axis=0) / count,
            np.sqrt(np.sum(known**2, axis=1) / count),
            np.sqrt(np.sum(known**2, axis=0) / count),
        )
    )
    if kind == "potential":
        return potential
    if kind == "strength":
        return strength
    combined = np.column_stack((potential, strength))
    if kind == "combined":
        return combined
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    outgoing = []
    incoming = []
    for i in range(len(matrix)):
        available = mask[i].copy()
        available[i] = False
        outgoing.append(np.quantile(matrix[i, available], levels))
        incoming.append(np.quantile(matrix[available, i], levels))
    return np.column_stack((combined, np.array(outgoing), np.array(incoming)))


def masked_feature_pair(
    source: FloatArray,
    target: FloatArray,
    source_mask: BoolArray,
    target_mask: BoolArray,
    contrast: float,
    kind: str,
) -> tuple[FloatArray, FloatArray]:
    """两侧共同列标准化；仅使用实际观测边，不读取评价ID。"""
    left = masked_features(source, source_mask, contrast, kind)
    right = masked_features(target, target_mask, contrast, kind)
    pool = np.concatenate((left, right))
    center = pool.mean(axis=0)
    scale = pool.std(axis=0)
    scale = np.where(scale >= 1e-8, scale, 1.0)
    return (left - center) / scale, (right - center) / scale


def connected_observation_mask(count: int, missing: float, seed: int) -> BoolArray:
    """随机生成树保证连通，再随机补边到给定数量；对角视作已知。"""
    if count < 3 or not 0 <= missing < 1:
        raise ValueError("Invalid graph size or missing fraction.")
    possible = count * (count - 1) // 2
    target = int(round(possible * (1 - missing)))
    if target < count - 1:
        raise ValueError("Requested density cannot support a connected graph.")
    result = np.eye(count, dtype=bool)
    if target == possible:
        return np.ones((count, count), dtype=bool)
    rng = np.random.default_rng(seed)
    order = rng.permutation(count)
    for i in range(1, count):
        a, b = int(order[i]), int(order[int(rng.integers(i))])
        result[a, b] = result[b, a] = True
    rows, cols = np.triu_indices(count, 1)
    remaining = np.flatnonzero(~result[rows, cols])
    rng.shuffle(remaining)
    for index in remaining[: target - (count - 1)]:
        a, b = int(rows[index]), int(cols[index])
        result[a, b] = result[b, a] = True
    return result
