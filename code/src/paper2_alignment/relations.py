"""几何与有向关系构造；所有输入行序必须由调用者绑定。"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def squared_distances(x: FloatArray, y: FloatArray | None = None) -> FloatArray:
    """返回平方欧氏距离；不在内部按每轮迭代重新归一化。"""
    x = np.asarray(x, dtype=np.float64)
    y = x if y is None else np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("Inputs must be matrices with equal feature dimension.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Inputs must be finite.")
    result = np.maximum(
        np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2 * x @ y.T, 0.0
    )
    return result


def directed_kernel(
    coordinates: FloatArray, sender: FloatArray, receiver: FloatArray, bandwidth: float = 0.25
) -> FloatArray:
    """空间高斯核乘发送/接收量；仅为潜在关系，不代表实测信号。"""
    if bandwidth <= 0 or not np.isfinite(bandwidth):
        raise ValueError("bandwidth must be finite and positive.")
    sender = np.asarray(sender, dtype=np.float64)
    receiver = np.asarray(receiver, dtype=np.float64)
    n = len(coordinates)
    if sender.shape != (n,) or receiver.shape != (n,):
        raise ValueError("Sender and receiver must match observation count.")
    if not np.isfinite(sender).all() or not np.isfinite(receiver).all():
        raise ValueError("Signals must be finite.")
    if np.min(sender) < 0 or np.min(receiver) < 0:
        raise ValueError("Signals must be nonnegative.")
    kernel = np.exp(-squared_distances(coordinates) / (2 * bandwidth**2))
    kernel *= sender[:, None] * receiver[None, :]
    np.fill_diagonal(kernel, 0.0)
    return kernel
