"""E03-B受控关系；合成核不解释为真实配体受体通信。"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .relations import squared_distances

FloatArray: TypeAlias = NDArray[np.float64]


def normalize_relation_pair(
    source: FloatArray, target: FloatArray, floor: float = 1e-12
) -> tuple[FloatArray, FloatArray, float]:
    """以两侧全部条目的共同RMS缩放，保留跨侧强度比。

    两矩阵须为有限方阵；允许有符号关系。极弱关系报错，不放大噪声。
    RMS相同不表示边长、稀疏性、入出强度或优化影响相同。
    """
    a, b = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    for value in (a, b):
        if value.ndim != 2 or value.shape[0] != value.shape[1] or not value.size:
            raise ValueError("Relations must be nonempty square matrices.")
        if not np.isfinite(value).all():
            raise ValueError("Relations must be finite.")
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("A positive finite RMS floor is required.")
    rms = float(np.sqrt((float(np.sum(a * a)) + float(np.sum(b * b))) / (a.size + b.size)))
    if rms <= floor:
        raise ValueError("Empty or weak relation: common RMS is below the declared floor.")
    return a / rms, b / rms, rms


def relation_parts(matrix: FloatArray) -> dict[str, float]:
    """报告矩阵条目RMS、非零比例和反对称能量占比；无生物解释。"""
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a finite nonempty square relation.")
    symmetric, skew = (a + a.T) / 2, (a - a.T) / 2
    energy = float(np.sum(a * a))
    return {
        "rms": float(np.sqrt(np.mean(a * a))),
        "nonzero_fraction": float(np.mean(a != 0)),
        "symmetric_energy": float(np.sum(symmetric * symmetric)),
        "skew_energy_fraction": float(np.sum(skew * skew) / energy) if energy else 0.0,
    }


def make_mechanism_pair(
    seed: int,
    mode: str,
    reference_count: int = 12,
    noise: float = 0.01,
    contrast: float = 0.35,
    bandwidth: float = 0.8,
) -> dict[str, np.ndarray]:
    """构造部分圆环与独立扰动的合成方向残差。

    每个参考ID容量1/N，两侧各删两个点，m来自共同ID。特征代价为零，
    专门制造几何歧义；不用于一般性能或真实LR主张。K=W*(1+c*(u_i-u_k))，
    对称部分为空间核W。conserved/reversed/absent分别保留、反转和去除
    方向潜势；两侧噪声独立。随机行序避免对角初始化包含真值。
    """
    if reference_count < 8 or reference_count % 2:
        raise ValueError("Reference count must be even and at least eight.")
    if mode not in {"conserved", "reversed", "absent"}:
        raise ValueError("Unknown relation-conservation mode.")
    if not np.isfinite([noise, contrast, bandwidth]).all():
        raise ValueError("Parameters must be finite.")
    if noise < 0 or bandwidth <= 0 or not 0 <= contrast < 0.5:
        raise ValueError("Invalid noise, bandwidth or contrast.")
    rng = np.random.default_rng(seed)
    n = reference_count
    angle = 2 * np.pi * np.arange(n) / n
    coordinates = np.column_stack((np.cos(angle), np.sin(angle)))
    latent = rng.uniform(-0.9, 0.9, n)
    ua = np.clip(latent + rng.normal(0, noise, n), -1, 1)
    ub = np.clip(latent + rng.normal(0, noise, n), -1, 1)
    if mode == "reversed":
        ub = -ub
    if mode == "absent":
        ua, ub = np.zeros(n), np.zeros(n)
    ids = np.arange(n)
    ia = rng.permutation(ids[~np.isin(ids, [0, 1])])
    ib = rng.permutation(ids[~np.isin(ids, [n // 2, n // 2 + 1])])
    rotation = np.array([[np.cos(0.37), -np.sin(0.37)], [np.sin(0.37), np.cos(0.37)]])
    xa, xb = coordinates[ia], coordinates[ib] @ rotation.T

    def kernel(points: FloatArray, potential: FloatArray) -> FloatArray:
        spatial = np.exp(-squared_distances(points) / (2 * bandwidth**2))
        result = spatial * (1 + contrast * (potential[:, None] - potential[None, :]))
        np.fill_diagonal(result, 0)
        return result

    return {
        "source_ids": ia,
        "target_ids": ib,
        "source_coordinates": xa,
        "target_coordinates": xb,
        "source_mass": np.full(len(ia), 1 / n),
        "target_mass": np.full(len(ib), 1 / n),
        "mass": np.asarray(len(np.intersect1d(ia, ib)) / n),
        "feature_cost": np.zeros((len(ia), len(ib))),
        "source_geometry": squared_distances(xa) / 4,
        "target_geometry": squared_distances(xb) / 4,
        "source_relation": kernel(xa, ua[ia]),
        "target_relation": kernel(xb, ub[ib]),
    }


def rigid_candidate_plans(
    source_ids: NDArray[np.int64],
    target_ids: NDArray[np.int64],
    reference_count: int,
    mass: float,
) -> dict[str, FloatArray]:
    """仅供事后有限候选诊断；不传给求解器或初始化。

    枚举圆环旋转/反射，均匀运输可用边；非共享的候选边也可获质量。
    返回受限集合，不构成连续软耦合全局求解。
    """
    result = {}
    for reflected in (False, True):
        for shift in range(reference_count):
            mapped = ((-source_ids if reflected else source_ids) + shift) % reference_count
            mask = mapped[:, None] == target_ids[None, :]
            count = int(mask.sum())
            if count and mass / count <= 1 / reference_count + 1e-12:
                name = ("reflection_" if reflected else "rotation_") + str(shift)
                result[name] = mask.astype(np.float64) * mass / count
    return result
