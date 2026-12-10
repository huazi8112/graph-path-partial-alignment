"""Adapter regression tests with analytic outcomes and frozen-core equivalence."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.io import mmwrite  # type: ignore[import-untyped]
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.lac_alignment import SpatialSlice, align_slices
from paper2_alignment.lac_input import load_slice
from paper2_alignment.lac_ot import build_cost
from paper2_alignment.local_geometry_ot import bounded_cost, expression_discrepancy


def _slice() -> SpatialSlice:
    x = np.array([[0, 0], [1, 0], [0, 2], [2, 3], [-1, 1], [-2, -1]], dtype=float)
    return SpatialSlice(
        np.eye(6) * 5, x, tuple(f"g{i}" for i in range(6)), tuple(f"s{i}" for i in range(6))
    )


def test_gene_join_blocking_and_frozen_cost() -> None:
    x = _slice()
    order = np.array([2, 5, 0, 3, 1, 4])
    y = SpatialSlice(
        csr_matrix(x.expression[order, ::-1]),
        x.coordinates[order] + 10,
        x.gene_ids[::-1],
        tuple(x.spot_ids[i] for i in order),
    )
    fitted = align_slices(x, y, expression_mode="preprocessed", block_size=2)
    expr = bounded_cost(expression_discrepancy(x.expression, x.expression[order]))
    frozen = build_cost(
        x.coordinates, y.coordinates, expr, neighbors=5, ridge=1e-5, min_ratio=1e-4, weight=0.5
    )
    assert fitted.estimated_count == 6
    np.testing.assert_allclose(fitted.design.cost, frozen.cost, atol=1e-14, rtol=0)
    np.testing.assert_allclose(fitted.transport.plan[order, np.arange(6)], 1 / 6, atol=1e-10)
    np.testing.assert_allclose(fitted.source_residual, 0, atol=1e-10)


def test_rectangular_equal_atom_mass_and_rejection() -> None:
    x = _slice()
    y = SpatialSlice(
        np.vstack([x.expression, np.full(6, 50)]),
        np.vstack([x.coordinates, [20, 30]]),
        x.gene_ids,
        x.spot_ids + ("extra",),
    )
    result = align_slices(x, y, expression_mode="preprocessed")
    assert result.mass == pytest.approx(6 / 7)
    assert result.estimated_count == 6
    np.testing.assert_allclose(result.transport.plan[:6, :6], np.eye(6) / 7, atol=1e-10)
    assert result.target_residual[-1] == pytest.approx(1 / 7)


def test_counts_normalize_full_gene_universe() -> None:
    x = _slice()
    y = replace(
        x,
        expression=np.column_stack([x.expression, np.full(6, 5)]),
        gene_ids=x.gene_ids + ("private_gene",),
    )
    result = align_slices(x, y, expression_mode="counts", mass=0)
    expected_raw = (np.log1p(10000) - np.log1p(5000)) ** 2 / 6
    assert result.expression_cost[0, 0] == pytest.approx(expected_raw / (1 + expected_raw))
    assert result.transport.plan.sum() == 0
    np.testing.assert_allclose(result.source_residual, 1 / 6)


def test_fractional_capacities_and_empty_estimated_graph() -> None:
    x = _slice()
    a = np.array([0.05, 0.10, 0.15, 0.20, 0.20, 0.30])
    result = align_slices(
        x, x, expression_mode="preprocessed", mass=0.43, source_capacity=a, target_capacity=a
    )
    assert result.transport.objective == pytest.approx(0)
    assert result.transport.plan.sum() == pytest.approx(0.43)
    assert result.transport.residual < 1e-8
    with pytest.raises(ValueError, match="equal atoms"):
        align_slices(x, x, expression_mode="preprocessed", source_capacity=a, target_capacity=a)
    empty = align_slices(
        x, replace(x, expression=x.expression + 100), expression_mode="preprocessed"
    )
    assert empty.estimated_count == 0 and empty.transport.plan.sum() == 0


@pytest.mark.parametrize("fault", ["ids", "genes", "nan", "zero_counts", "few", "budget"])
def test_input_failures(fault: str) -> None:
    x = _slice()
    y = x
    budget = 100
    if fault == "ids":
        y = replace(x, spot_ids=("duplicate",) * 6)
    elif fault == "genes":
        y = replace(x, gene_ids=tuple("other" + str(i) for i in range(6)))
    elif fault == "nan":
        y = replace(x, expression=np.full((6, 6), np.nan))
    elif fault == "zero_counts":
        y = replace(x, expression=np.zeros((6, 6)))
    elif fault == "few":
        y = replace(x, coordinates=x.coordinates[:4])
    else:
        budget = 20
    with pytest.raises(ValueError):
        align_slices(x, y, expression_mode="counts", max_pairs=budget)


def test_matrix_market_and_npz_identity_contract(tmp_path: Path) -> None:
    x = _slice()
    mmwrite(tmp_path / "matrix.mtx", csr_matrix(x.expression.T))
    (tmp_path / "genes.tsv").write_text("\n".join(x.gene_ids) + "\n", encoding="utf-8")
    (tmp_path / "barcodes.tsv").write_text("\n".join(x.spot_ids) + "\n", encoding="utf-8")
    (tmp_path / "positions.csv").write_text(
        "spot_id,x,y\n"
        + "".join(
            f"{s},{v[0]},{v[1]}\n"
            for s, v in zip(x.spot_ids[::-1], x.coordinates[::-1], strict=True)
        ),
        encoding="utf-8",
    )
    (tmp_path / "slice.json").write_text(
        json.dumps(
            {
                "matrix": "matrix.mtx",
                "genes": "genes.tsv",
                "barcodes": "barcodes.tsv",
                "positions": "positions.csv",
                "orientation": "genes_by_spots",
            }
        ),
        encoding="utf-8",
    )
    loaded, files = load_slice(tmp_path / "slice.json", tmp_path)
    assert len(files) == 5 and loaded.gene_ids == x.gene_ids
    np.testing.assert_array_equal(loaded.coordinates, x.coordinates)
    np.testing.assert_array_equal(loaded.expression.toarray(), x.expression)
    counts = csr_matrix(x.expression)
    np.savez(
        tmp_path / "slice.npz",
        data=counts.data,
        indices=counts.indices,
        indptr=counts.indptr,
        shape=counts.shape,
        coordinates=x.coordinates,
        gene_ids=np.array(x.gene_ids),
        spot_ids=np.array(x.spot_ids),
    )
    loaded, _ = load_slice(tmp_path / "slice.npz", tmp_path)
    np.testing.assert_array_equal(loaded.expression.toarray(), x.expression)
    with pytest.raises(ValueError, match="selected project"):
        load_slice(tmp_path / "slice.npz", tmp_path / "outside")
    np.savez(
        tmp_path / "scalar_ids.npz",
        expression=x.expression,
        coordinates=x.coordinates,
        gene_ids=np.array("abcdef"),
        spot_ids=np.array(x.spot_ids),
    )
    with pytest.raises(ValueError, match="one-dimensional"):
        load_slice(tmp_path / "scalar_ids.npz", tmp_path)
