"""Small references for the P10-3 reliability and budget rules."""

import numpy as np
import pytest

from paper2_alignment.lac_reliability import mutual_budget, reliable_cost


def test_mutual_budget_requires_absolute_and_two_sided_margins() -> None:
    cost = np.array([[0.1, 0.4, 0.8], [0.3, 0.1, 0.8], [0.6, 0.9, 0.8]])
    raw = np.full((3, 3), 0.2)
    raw[0, 0] = 0.01
    raw[1, 1] = 0.25
    assert mutual_budget(cost, raw, 0.34, 0.005) == [(0, 0)]
    cost[1, 0] = 0.102
    assert mutual_budget(cost, raw, 0.34, 0.005) == []


def test_rank_fallback_keeps_edges() -> None:
    x = np.column_stack((np.arange(8), np.zeros(8))).astype(float)
    expression = np.arange(64, dtype=float).reshape(8, 8) / 64
    r = reliable_cost(
        x,
        x,
        expression,
        neighbors=5,
        ridge=1e-5,
        min_ratio=1e-4,
        weight=0.5,
        gap_scale=0.15,
        spectrum_scale=0.02,
    )
    assert np.array_equal(r.cost, expression)
    assert not r.edge_reliability.any()


def test_effective_size_and_relative_jackknife_match_direct_algebra() -> None:
    x = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [8, 8]], dtype=float)
    r = reliable_cost(
        x,
        x,
        np.zeros((7, 7)),
        neighbors=5,
        ridge=1e-5,
        min_ratio=1e-4,
        weight=0.5,
        gap_scale=0.15,
        spectrum_scale=0.02,
    )
    offsets = x[r.geometry.source.members[0, 1:]]
    cov = offsets.T @ offsets / len(offsets)
    h = np.diag(offsets @ np.linalg.inv(cov) @ offsets.T) / len(offsets)
    assert r.source.effective_size[0] == pytest.approx(4 / np.sum(h**2))
    values = []
    for i in range(len(offsets)):
        u = np.delete(offsets, i, axis=0)
        values.extend(np.linalg.eigvals(np.linalg.solve(cov, u.T @ u / len(u) - cov)))
    assert r.source.jackknife_relative[0] == pytest.approx(np.max(np.abs(values)))
