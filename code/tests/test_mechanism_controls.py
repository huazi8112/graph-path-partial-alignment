"""独立微型参照及机制生成器的边界；不证明真实组织有效。"""

import numpy as np
import pytest

from paper2_alignment.mechanism_controls import (
    make_mechanism_pair,
    normalize_relation_pair,
    relation_parts,
    rigid_candidate_plans,
)
from paper2_alignment.objective import structure_value_gradient
from paper2_alignment.partial_transport import feasibility


def test_common_rms_and_cross_side_ratio() -> None:
    """共同缩放不分别消除两侧强度差。"""
    a, b, divisor = normalize_relation_pair(np.ones((2, 2)), np.full((3, 3), 2.0))
    assert np.sqrt(
        (float(np.sum(a**2)) + float(np.sum(b**2))) / (a.size + b.size)
    ) == pytest.approx(1)
    assert b[0, 0] / a[0, 0] == pytest.approx(2)
    assert divisor == pytest.approx(np.sqrt(40 / 13))
    for bad in (np.zeros((2, 2)), np.full((2, 2), 1e-15)):
        with pytest.raises(ValueError):
            normalize_relation_pair(bad, bad)
    with pytest.raises(ValueError):
        normalize_relation_pair(np.ones((2, 3)), np.ones((2, 2)))


def test_loss_scaling_and_directed_decomposition() -> None:
    """以直接四重求和核对平方缩放与分解，包含非满边缘计划。"""
    rng = np.random.default_rng(907)
    a, b, p = rng.normal(size=(3, 3)), rng.normal(size=(2, 2)), rng.random((3, 2)) / 20
    direct = sum(
        (a[i, k] - b[j, ell]) ** 2 * p[i, j] * p[k, ell]
        for i in range(3)
        for k in range(3)
        for j in range(2)
        for ell in range(2)
    )
    actual = structure_value_gradient(p, a, b)[0]
    assert actual == pytest.approx(direct, abs=1e-12)
    assert structure_value_gradient(p, 3 * a, 3 * b)[0] == pytest.approx(9 * direct)
    symmetric = structure_value_gradient(p, (a + a.T) / 2, (b + b.T) / 2)[0]
    skew = structure_value_gradient(p, (a - a.T) / 2, (b - b.T) / 2)[0]
    assert actual == pytest.approx(symmetric + skew, abs=1e-12)


@pytest.mark.parametrize("mode", ["conserved", "absent", "reversed"])
def test_mechanism_feasible_candidates_and_ambiguity(mode: str) -> None:
    """有限候选几何平局；方向缺失时关系也不区分。"""
    pair = make_mechanism_pair(907, mode)
    candidates = rigid_candidate_plans(
        pair["source_ids"], pair["target_ids"], 12, float(pair["mass"])
    )
    assert len(candidates) == 24
    values = {}
    for name, p in candidates.items():
        assert (
            max(feasibility(p, pair["source_mass"], pair["target_mass"], pair["mass"]).values())
            < 1e-12
        )
        assert (
            abs(structure_value_gradient(p, pair["source_geometry"], pair["target_geometry"])[0])
            < 1e-12
        )
        values[name] = structure_value_gradient(
            p, pair["source_relation"], pair["target_relation"]
        )[0]
    if mode == "absent":
        assert max(abs(v) for v in values.values()) < 1e-12
        assert relation_parts(pair["source_relation"])["skew_energy_fraction"] == pytest.approx(0)
    if mode == "conserved":
        assert min(values, key=lambda name: values[name]) == "rotation_0"
    assert pair["source_relation"].min() >= 0
    assert pair["mass"] == pytest.approx(8 / 12)


def test_mechanism_reproducibility_and_invalid_inputs() -> None:
    """相同配置确定性生成；拒绝非法参数。"""
    first, second = make_mechanism_pair(19, "conserved"), make_mechanism_pair(19, "conserved")
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    with pytest.raises(ValueError):
        make_mechanism_pair(19, "conserved", reference_count=7)
    with pytest.raises(ValueError):
        make_mechanism_pair(19, "unknown")
