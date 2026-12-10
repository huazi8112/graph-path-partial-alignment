"""从观测有向矩阵提取节点势、强度与完整图上的循环残差。"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def decompose_relation(matrix: FloatArray, contrast: float) -> dict[str, FloatArray]:
    """完整正对称核上分解Delta=(K-K.T)/(contrast*(K+K.T))。

    返回零均值节点势、势差和零行和反对称残差；不读取位置或评价ID。
    仅适用于本轮稠密正核，不宣称适用于缺边/低可靠性真实网络。
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 3:
        raise ValueError("Expected a square relation of order at least three.")
    if not np.isfinite(matrix).all() or not np.isfinite(contrast) or contrast <= 0:
        raise ValueError("Expected finite relations and positive contrast.")
    symmetric = (matrix + matrix.T) / 2
    mask = ~np.eye(len(matrix), dtype=bool)
    if np.any(symmetric[mask] <= 0):
        raise ValueError("The pilot requires a complete positive off-diagonal kernel.")
    delta = np.divide(
        (matrix - matrix.T) / 2, contrast * symmetric, out=np.zeros_like(matrix), where=mask
    )
    potential = delta.mean(axis=1)
    gradient = potential[:, None] - potential[None, :]
    residual = delta - gradient
    return {
        "symmetric": symmetric,
        "delta": delta,
        "potential": potential,
        "gradient": gradient,
        "residual": residual,
    }


def node_attribute_pair(
    source: FloatArray, target: FloatArray, contrast: float, kind: str
) -> tuple[FloatArray, FloatArray]:
    """提取势/出入均值与RMS；两侧共同列标准差缩放，不匹配评价标签。"""
    if kind not in ("potential", "strength", "combined"):
        raise ValueError("Unknown node-attribute representation.")
    features = []
    for matrix in (source, target):
        potential = decompose_relation(matrix, contrast)["potential"][:, None]
        strength = np.column_stack(
            (
                matrix.mean(axis=1),
                matrix.mean(axis=0),
                np.sqrt(np.mean(matrix**2, axis=1)),
                np.sqrt(np.mean(matrix**2, axis=0)),
            )
        )
        features.append(
            potential
            if kind == "potential"
            else strength if kind == "strength" else np.column_stack((potential, strength))
        )
    common = np.concatenate(features)
    center = common.mean(axis=0)
    scale = common.std(axis=0)
    scale = np.where(scale >= 1e-8, scale, 1.0)
    return (features[0] - center) / scale, (features[1] - center) / scale


def reconstructed_relation(matrix: FloatArray, contrast: float, component: str) -> FloatArray:
    """保留观测对称核，仅重建势差或循环残差；不截断可能出现的符号。"""
    if component not in ("gradient", "residual"):
        raise ValueError("Unknown relation component.")
    parts = decompose_relation(matrix, contrast)
    return parts["symmetric"] * (1 + contrast * parts[component])
