"""完整观测图的节点势、强度与出入边分布描述。"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .relation_features import decompose_relation

FloatArray: TypeAlias = NDArray[np.float64]


def distribution_features(matrix: FloatArray, contrast: float) -> FloatArray:
    """返回(n,15)特征：节点势、出入均值/RMS和各五个非对角分位数。

    节点顺序取自矩阵行列；同一图内重排只重排行，不使用跨图真实身份。
    此实现只适用于完整正核，不把缺失边当零。
    """
    n = len(matrix)
    potential = decompose_relation(matrix, contrast)["potential"][:, None]
    mask = ~np.eye(n, dtype=bool)
    outgoing = matrix[mask].reshape(n, n - 1)
    incoming = matrix.T[mask].reshape(n, n - 1)
    moments = np.column_stack(
        (
            matrix.mean(1),
            matrix.mean(0),
            np.sqrt(np.mean(matrix**2, axis=1)),
            np.sqrt(np.mean(matrix**2, axis=0)),
        )
    )
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    return np.column_stack(
        (
            potential,
            moments,
            np.quantile(outgoing, quantiles, axis=1).T,
            np.quantile(incoming, quantiles, axis=1).T,
        )
    )


def distribution_pair(
    source: FloatArray, target: FloatArray, contrast: float
) -> tuple[FloatArray, FloatArray]:
    """两侧共同标准化每列；低方差列使用尺度1，不读取身份标签。"""
    left, right = distribution_features(source, contrast), distribution_features(target, contrast)
    joined = np.concatenate((left, right))
    center, scale = joined.mean(axis=0), joined.std(axis=0)
    scale = np.where(scale >= 1e-8, scale, 1.0)
    return (left - center) / scale, (right - center) / scale
