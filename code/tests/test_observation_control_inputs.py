"""Small generator checks; no real data, old tests or optimization calls."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.natural_pair_inputs import NaturalSliceMetadata
from paper2_alignment.observation_control_inputs import make_control, thin_counts


def test_thinning_preserves_original_and_is_reproducible() -> None:
    source = csr_matrix(np.arange(80).reshape(10, 8))
    before = source.copy()
    first = thin_counts(source, 0.5, 1, 0)
    second = thin_counts(source, 0.5, 1, 0)
    assert (source != before).nnz == 0
    assert (first != second).nnz == 0
    assert (first - source).max() <= 0 and first.min() >= 0
    assert (first != thin_counts(source, 0.5, 1, 1)).nnz > 0


def test_full_retention_and_invalid_probability() -> None:
    source = csr_matrix([[1, 2], [0, 4]])
    assert (thin_counts(source, 1.0, 2, 0) != source).nnz == 0
    for value in (0.0, -0.1, 1.1):
        with pytest.raises(ValueError):
            thin_counts(source, value, 1, 0)


def test_noninteger_counts_rejected() -> None:
    with pytest.raises(ValueError):
        thin_counts(csr_matrix([[0.5, 2.0]]), 0.5, 1, 0)


def test_crop_truth_and_normalization_are_bound(tmp_path: Path) -> None:
    n, g = 80, 2001
    positions = np.column_stack(
        (np.ones(n), np.arange(n), np.arange(n), 2 * np.arange(n), 3 * np.arange(n))
    )
    genes = tuple(f"g{i:04}" for i in range(g))
    metadata = NaturalSliceMetadata(
        "fixture", tmp_path / "unused.h5", genes, tuple(f"spot{i}" for i in range(n)), positions, {}
    )
    original = csr_matrix(np.full((n, g), 8, dtype=np.int64))
    pair, truth, thinned, stats = make_control(
        metadata, np.arange(n), original, genes[:2000], np.arange(2000), 1, 0.5
    )
    assert len(truth.true_pairs()) == stats["shared"]
    assert pair.mass == stats["shared"] / max(stats["nodes"])
    assert not np.array_equal(pair.source.features[:10], pair.target.features[:10])
    total = np.asarray(thinned[0][:, :2000].sum(1)).ravel()
    expected = np.log1p(10000 * thinned[0][:, :2000].toarray() / total[:, None])
    np.testing.assert_allclose(pair.source.features, expected, rtol=1e-15, atol=0)
