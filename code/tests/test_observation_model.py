"""Artificial generator/operator checks; no formal cohort, fitting or alignment."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from paper2_alignment import learned_geometry as lg
from paper2_alignment import observation_model as om


def fixture_points() -> om.Array:
    """Interior points only; parameters are for component tests, not study cases."""
    theta = np.array([0.2, 0.8, 1.7, 2.8, 4.3, 5.5])
    r = 1.0 + np.array([-0.04, 0.02, 0.05, -0.03, 0.01, -0.02])
    return np.column_stack([r * np.cos(theta), r * np.sin(theta)])


@pytest.mark.parametrize("eta", [0.0, 0.25, -0.2])
def test_warp_inverse_and_orientation(eta: float) -> None:
    x = fixture_points()
    y = om.radial_warp(x, 1.0, 0.1, eta)
    assert np.allclose(om.inverse_radial_warp(y, 1.0, 0.1, eta), x, rtol=0, atol=5e-15)
    b = om.warp_jacobian(x, 1.0, 0.1, eta)
    assert np.all(np.linalg.det(b) > 0)
    assert np.allclose(
        x / np.linalg.norm(x, axis=1)[:, None],
        y / np.linalg.norm(y, axis=1)[:, None],
        rtol=0,
        atol=3e-15,
    )


def test_warp_fixes_both_annular_boundaries() -> None:
    theta = np.array([0.0, 0.4, 1.2, 2.4, 3.8, 5.7])
    for r in (0.9, 1.1):
        x = r * np.column_stack([np.cos(theta), np.sin(theta)])
        assert np.allclose(om.radial_warp(x, 1.0, 0.1, 0.25), x, rtol=0, atol=5e-15)


def test_warp_jacobian_matches_finite_difference() -> None:
    x = fixture_points()
    b = om.warp_jacobian(x, 1.0, 0.1, 0.25)
    eps = 1e-6
    for axis in (0, 1):
        delta = np.zeros_like(x)
        delta[:, axis] = eps
        numerical = (
            om.radial_warp(x + delta, 1.0, 0.1, 0.25) - om.radial_warp(x - delta, 1.0, 0.1, 0.25)
        ) / (2 * eps)
        assert np.allclose(numerical, b[:, :, axis], rtol=1e-7, atol=2e-9)


def test_observed_field_jacobian_matches_finite_difference() -> None:
    y = om.radial_warp(fixture_points(), 1.0, 0.1, -0.2)
    q = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    _, jac = om.observed_field_and_jacobian(y, 1.0, 0.1, -0.2, q)
    eps = 1e-6
    for axis in (0, 1):
        delta = np.zeros_like(y)
        delta[:, axis] = eps
        plus, _ = om.observed_field_and_jacobian(y + delta, 1.0, 0.1, -0.2, q)
        minus, _ = om.observed_field_and_jacobian(y - delta, 1.0, 0.1, -0.2, q)
        assert np.allclose((plus - minus) / (2 * eps), jac[:, :, axis], rtol=2e-7, atol=3e-9)


def test_raw_pullback_is_coordinate_covariant() -> None:
    x = fixture_points()
    y = om.radial_warp(x, 1.0, 0.1, 0.25)
    _, jx = om.cylinder_field(x, 1.0, np.eye(3))
    _, jy = om.observed_field_and_jacobian(y, 1.0, 0.1, 0.25, np.eye(3))
    b = om.warp_jacobian(x, 1.0, 0.1, 0.25)
    reconstructed = np.einsum("nji,njk,nkl->nil", b, lg.pullback(jy), b)
    assert np.allclose(reconstructed, lg.pullback(jx), rtol=1e-13, atol=1e-13)
    assert np.linalg.eigvalsh(lg.pullback(jy)).min() > 0


def test_channel_rotation_does_not_change_metric() -> None:
    x = fixture_points()
    q = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    _, a = om.cylinder_field(x, 1.0, np.eye(3))
    _, b = om.cylinder_field(x, 1.0, q)
    assert np.allclose(lg.pullback(a), lg.pullback(b), rtol=0, atol=1e-15)


def test_feature_chords_need_not_equal_shared_intrinsic_lengths() -> None:
    u = np.array([0.1, 0.7, 1.2])
    z = np.array([0.0, 0.02, -0.03])
    lengths = []
    for radius in (1.0, 2.0):
        x = np.column_stack([(radius + z) * np.cos(u / radius), (radius + z) * np.sin(u / radius)])
        f, _ = om.cylinder_field(x, radius, np.eye(3))
        lengths.append(float(np.linalg.norm(f[0] - f[2])))
    assert abs(lengths[0] - lengths[1]) > 1e-3
    # Intrinsic strip separation of the same pair remains independent of R.
    assert np.hypot(u[2] - u[0], z[2] - z[0]) > max(lengths)


def test_public_input_has_no_hidden_calibration_or_truth_fields() -> None:
    assert {f.name for f in fields(om.SliceObservation)} == {
        "coordinates",
        "features",
        "markers",
        "capacities",
        "mass",
        "center",
    }
    x = fixture_points()
    features, _ = om.cylinder_field(x, 1.0, np.eye(3))
    observation = om.SliceObservation(x, features, (0, 1, 2, 3), np.full(4, 0.25), 1.0)
    observation.validate()


def test_invalid_public_mass_is_rejected() -> None:
    x = fixture_points()
    with pytest.raises(ValueError, match="fixed mass"):
        om.SliceObservation(x, np.ones((6, 3)), (0, 1, 2, 3), np.full(4, 0.25), 1.1).validate()


@pytest.mark.parametrize("eta", [-0.5, 0.5])
def test_noninvertible_strength_is_rejected(eta: float) -> None:
    with pytest.raises(ValueError, match="eta"):
        om.radial_warp(fixture_points(), 1.0, 0.1, eta)


def test_nonorthogonal_feature_transform_is_rejected() -> None:
    with pytest.raises(ValueError, match="orthogonal"):
        om.cylinder_field(fixture_points(), 1.0, 2 * np.eye(3))
