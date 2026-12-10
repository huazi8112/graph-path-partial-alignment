"""Independent small references for rooted geometry and fixed-mass partial OT."""

import numpy as np
import pytest

from paper2_alignment.local_geometry_ot import (
    estimate_cardinality,
    geometry_costs,
    neighborhoods,
    solve,
)


def test_rooted_patch_detects_angle_when_radii_agree() -> None:
    x = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    y = np.array([[0, 0], [1, 0], [-1, 0]], dtype=float)
    radial, patch = geometry_costs(neighborhoods(x, 2), neighborhoods(y, 2))
    expected = (2 - np.sqrt(2)) ** 2 / 3
    assert radial[0, 0] == 0
    assert patch[0, 0] == pytest.approx(expected / (1 + expected))


def test_similarity_permutation_and_anisotropy() -> None:
    x = np.array([[0, 0], [1, 0], [0, 2], [-2, -1]], dtype=float)
    perm = [2, 3, 1, 0]
    y = (3 * x[:, ::-1] + [20, -13])[perm]
    _, patch = geometry_costs(neighborhoods(x, 3), neighborhoods(y, 3))
    assert np.max(patch[perm, np.arange(4)]) < 1e-25
    _, anisotropic = geometry_costs(neighborhoods(x, 3), neighborhoods(x * [3, 1], 3))
    assert anisotropic[0, 0] > 0
    with pytest.raises(ValueError, match="zero RMS"):
        neighborhoods(np.zeros((4, 2)), 2)


def test_fixed_mass_lp_and_zero_case() -> None:
    cost = np.array([[2, 1], [0, 3]], dtype=float)
    a, b = np.array([0.3, 0.7]), np.array([0.4, 0.6])
    result = solve(cost, a, b, 0.5)
    assert result.plan == pytest.approx(np.array([[0, 0.1], [0.4, 0]]))
    assert result.objective == pytest.approx(0.1)
    assert result.dual_bound == pytest.approx(0.1)
    assert solve(cost, a, b, 0).plan.sum() == 0
    with pytest.raises(ValueError, match="capacity"):
        solve(cost, a, b, 1.1)


def test_observation_mass_proxy_is_one_to_one() -> None:
    d = np.array([[0, 2, 2], [0, 2, 2], [2, 0, 2]], dtype=float)
    assert estimate_cardinality(d, 0.5) == 2
    assert estimate_cardinality(d + 1, 0.5) == 0
