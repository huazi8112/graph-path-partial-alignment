"""观测掩码：完整图退化、独立四指标、未知值隔离和连通性。"""

import numpy as np
import pytest
from numpy.typing import NDArray

from paper2_alignment.masked_relations import (
    connected_observation_mask,
    masked_component,
    masked_decomposition,
    masked_feature_pair,
    validate_mask,
)
from paper2_alignment.masked_transport import masked_structure_value_gradient
from paper2_alignment.node_distribution import distribution_pair
from paper2_alignment.objective import structure_value_gradient
from paper2_alignment.relation_features import decompose_relation, node_attribute_pair


def relation(n: int, rng: np.random.Generator) -> NDArray[np.float64]:
    sym = rng.uniform(0.5, 1.2, (n, n))
    sym = (sym + sym.T) / 2
    np.fill_diagonal(sym, 0)
    skew = rng.uniform(-0.2, 0.2, (n, n))
    skew = (skew - skew.T) / 2
    return sym * (1 + 0.35 * skew)


def test_full_observation_matches_existing_implementation() -> None:
    rng = np.random.default_rng(7)
    a, b = relation(6, rng), relation(5, rng)
    p = rng.uniform(0, 1, (6, 5))
    ma, mb = np.ones(a.shape, bool), np.ones(b.shape, bool)
    got = masked_structure_value_gradient(p, a, b, ma, mb)
    expected = structure_value_gradient(p, a, b)
    assert np.allclose(got[0], expected[0], atol=1e-12)
    assert np.allclose(got[1], expected[1], atol=1e-12)
    new, old = masked_decomposition(a, ma, 0.35), decompose_relation(a, 0.35)
    for key in ("symmetric", "delta", "potential", "gradient", "residual"):
        assert np.allclose(new[key], old[key], atol=1e-12)
    for kind in ("potential", "strength", "combined", "distribution"):
        got_pair = masked_feature_pair(a, b, ma, mb, 0.35, kind)
        expected_pair = (
            distribution_pair(a, b, 0.35)
            if kind == "distribution"
            else node_attribute_pair(a, b, 0.35, kind)
        )
        assert all(np.allclose(x, y, atol=1e-12) for x, y in zip(got_pair, expected_pair))


def test_masked_direct_formula_gradient_and_unknown_value_isolation() -> None:
    rng = np.random.default_rng(9)
    a, b = relation(6, rng), relation(5, rng)
    ma = connected_observation_mask(6, 0.3, 11)
    mb = connected_observation_mask(5, 0.3, 12)
    av, bv = np.where(ma, a, np.nan), np.where(mb, b, np.nan)
    plan = rng.uniform(0, 0.2, (6, 5))
    actual, gradient = masked_structure_value_gradient(plan, av, bv, ma, mb)
    loss = (np.where(ma, av, 0)[:, :, None, None] - np.where(mb, bv, 0)[None, None, :, :]) ** 2
    loss *= ma[:, :, None, None] & mb[None, None, :, :]
    direct = float(np.sum(loss * plan[:, None, :, None] * plan[None, :, None, :]))
    direct_grad = np.einsum("ikjl,kl->ij", loss, plan) + np.einsum("ikjl,ij->kl", loss, plan)
    assert np.allclose(actual, direct, atol=1e-12)
    assert np.allclose(gradient, direct_grad, atol=1e-12)
    direction = rng.normal(size=plan.shape)
    eps = 1e-6
    diff = (
        masked_structure_value_gradient(plan + eps * direction, av, bv, ma, mb)[0]
        - masked_structure_value_gradient(plan - eps * direction, av, bv, ma, mb)[0]
    ) / (2 * eps)
    assert np.isclose(diff, np.sum(gradient * direction), atol=1e-8)
    aother, bother = np.where(ma, a, 1e30), np.where(mb, b, -1e30)
    other = masked_structure_value_gradient(plan, aother, bother, ma, mb)
    assert np.allclose(actual, other[0]) and np.allclose(gradient, other[1])
    for kind in ("potential", "strength", "combined", "distribution"):
        left = masked_feature_pair(av, bv, ma, mb, 0.35, kind)
        right = masked_feature_pair(aother, bother, ma, mb, 0.35, kind)
        assert all(np.allclose(x, y) for x, y in zip(left, right))
    assert np.isnan(masked_component(av, ma, 0.35, "residual")[~ma]).all()


def test_masks_are_paired_connected_nested_and_invalid_masks_fail() -> None:
    matrix = np.ones((24, 24))
    low, high = connected_observation_mask(24, 0.1, 31), connected_observation_mask(24, 0.3, 31)
    assert np.all(high <= low)
    for mask, missing in ((low, 0.1), (high, 0.3)):
        validate_mask(matrix, mask)
        assert np.array_equal(mask, mask.T)
        assert (np.sum(mask) - 24) // 2 == round(276 * (1 - missing))
    asymmetric = low.copy()
    asymmetric[0, 1] = not asymmetric[1, 0]
    with pytest.raises(ValueError):
        validate_mask(matrix, asymmetric)
    with pytest.raises(ValueError):
        validate_mask(matrix, np.eye(24, dtype=bool))
