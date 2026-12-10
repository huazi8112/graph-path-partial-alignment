import numpy as np

from paper2_alignment.objective import AlignmentObjective, structure_value_gradient


def test_directed_value_matches_explicit_four_index_sum() -> None:
    rng = np.random.default_rng(4)
    a, b, p = rng.random((3, 3)), rng.random((2, 2)), rng.random((3, 2))
    expected = sum(
        (a[i, k] - b[j, ell]) ** 2 * p[i, j] * p[k, ell]
        for i in range(3)
        for k in range(3)
        for j in range(2)
        for ell in range(2)
    )
    assert np.isclose(structure_value_gradient(p, a, b)[0], expected, atol=1e-12)


def test_directed_gradient_matches_central_difference() -> None:
    rng = np.random.default_rng(8)
    a, b, p = rng.random((3, 3)), rng.random((2, 2)), rng.random((3, 2))
    objective = AlignmentObjective(rng.random((3, 2)), [("directed", a, b, 0.7)], 0.6)
    analytic = objective.evaluate(p)[1]
    for index in np.ndindex(p.shape):
        plus, minus = p.copy(), p.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        numeric = (objective.evaluate(plus)[0] - objective.evaluate(minus)[0]) / 2e-6
        assert np.isclose(analytic[index], numeric, atol=1e-7, rtol=1e-7)


def test_quadratic_line_prediction_matches_direct_evaluation() -> None:
    rng = np.random.default_rng(3)
    obj = AlignmentObjective(
        rng.random((3, 2)), [("k", rng.random((3, 3)), rng.random((2, 2)), 0.2)], 1
    )
    p, q = rng.random((3, 2)), rng.random((3, 2))
    value, gradient, _ = obj.evaluate(p)
    slope = float(np.sum(gradient * (q - p)))
    curve = obj.evaluate(q)[0] - value - slope
    for alpha in [0.1, 0.5, 0.9]:
        assert np.isclose(
            obj.evaluate(p + alpha * (q - p))[0], value + alpha * slope + alpha**2 * curve
        )
