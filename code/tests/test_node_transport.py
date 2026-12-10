"""规范平移消去的直接参照、差分与固定质量二次线段。"""

import numpy as np
import pytest

from paper2_alignment.node_transport import NodeAttributeObjective
from paper2_alignment.objective import AlignmentObjective


def test_profile_value_gradient_and_translation_invariance() -> None:
    rng = np.random.default_rng(17)
    a, b = rng.normal(size=(3, 2)), rng.normal(size=(4, 2))
    p = rng.uniform(0.1, 1, (3, 4))
    p *= 0.7 / p.sum()
    base = AlignmentObjective(np.zeros((3, 4)), [], 0.7)
    objective = NodeAttributeObjective(base, a, b, 0.4)
    value, gradient, _ = objective.evaluate(p)
    offset = sum(p[i, j] * (a[i] - b[j]) for i in range(3) for j in range(4)) / p.sum()
    direct = (
        sum(p[i, j] * np.mean((a[i] - b[j] - offset) ** 2) for i in range(3) for j in range(4))
        * 0.4
        / 0.7
    )
    assert value == pytest.approx(direct, abs=1e-12)
    direction = rng.normal(size=p.shape)
    step = 1e-6
    derivative = (
        objective.evaluate(p + step * direction)[0] - objective.evaluate(p - step * direction)[0]
    ) / (2 * step)
    assert float(np.sum(gradient * direction)) == pytest.approx(derivative, abs=1e-8)
    translated = NodeAttributeObjective(
        base, a + np.array([2.0, -3.0]), b + np.array([-4.0, 1.0]), 0.4
    )
    assert translated.evaluate(p)[0] == pytest.approx(value, abs=1e-12)
    np.testing.assert_allclose(translated.evaluate(p)[1], gradient, atol=1e-12)


def test_fixed_mass_segment_remains_quadratic() -> None:
    rng = np.random.default_rng(23)
    p, q = rng.uniform(0.1, 1, (2, 3)), rng.uniform(0.1, 1, (2, 3))
    p *= 0.8 / p.sum()
    q *= 0.8 / q.sum()
    o = NodeAttributeObjective(
        AlignmentObjective(np.zeros((2, 3)), [], 0.8),
        rng.normal(size=(2, 2)),
        rng.normal(size=(3, 2)),
        0.3,
    )
    f0, g, _ = o.evaluate(p)
    slope = float(np.sum(g * (q - p)))
    curvature = o.evaluate(q)[0] - f0 - slope
    for t in (0.25, 0.8):
        assert o.evaluate(p + t * (q - p))[0] == pytest.approx(
            f0 + slope * t + curvature * t * t, abs=1e-12
        )


def test_invalid_weight_rejected() -> None:
    with pytest.raises(ValueError):
        NodeAttributeObjective(
            AlignmentObjective(np.zeros((3, 3)), [], 0.7),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            np.inf,
        )
