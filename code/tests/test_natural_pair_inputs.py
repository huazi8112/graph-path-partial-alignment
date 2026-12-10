"""New natural-input invariants only; not old annotation/browser test repeats."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.natural_pair_inputs import (
    NaturalSliceMetadata,
    array_coordinates,
    gene_partition,
    hash_order,
    prepare_feature_split,
    select_nodes,
)


def test_hash_selection_does_not_read_counts() -> None:
    positions = np.array([[1, 0, 0, 10, 20], [1, 0, 2, 10, 30], [1, 1, 1, 20, 25]])
    meta = NaturalSliceMetadata(
        "fixture", Path("not_opened.h5"), ("g0", "g1"), ("a", "b", "c"), positions, {}
    )
    selected, record = select_nodes(meta, count=2)
    assert len(set(selected)) == 2
    assert record["eligible_nodes"] == 3
    assert record["no_cross_section_identity_assumed"] is True


def test_hash_rejects_duplicate_ids_and_is_deterministic() -> None:
    assert np.array_equal(hash_order(("c", "a", "b"), "x"), hash_order(("c", "a", "b"), "x"))
    with pytest.raises(ValueError, match="Duplicate"):
        hash_order(("a", "a"), "x")


def test_array_units_and_bad_parity() -> None:
    xy = array_coordinates(np.array([[0, 0], [0, 2], [1, 1]]))
    assert np.array_equal(xy[:, 0], [0, 1, 0.5])
    assert xy[2, 1] == np.sqrt(3) / 2
    with pytest.raises(ValueError, match="parity"):
        array_coordinates(np.array([[0, 0], [0, 1]]))


def test_gene_split_is_disjoint_and_covers_original_ids() -> None:
    genes = tuple(f"g{i}" for i in range(20))
    train, heldout = gene_partition(genes)
    assert len(train) == 16 and len(heldout) == 4
    assert not set(train) & set(heldout)
    assert set(train) | set(heldout) == set(range(20))


def test_heldout_perturbation_cannot_change_predictor_features() -> None:
    genes = tuple(f"g{i}" for i in range(20))
    _, heldout = gene_partition(genes)
    counts = np.arange(1, 101).reshape(5, 20)
    first = prepare_feature_split(csr_matrix(counts), csr_matrix(counts[::-1]), genes)
    changed = counts.copy()
    changed[:, heldout[0]] *= 1000
    second = prepare_feature_split(csr_matrix(changed), csr_matrix(changed[::-1]), genes)
    assert first["input_gene_ids"] == second["input_gene_ids"]
    assert np.array_equal(first["xf"], second["xf"])
    assert np.array_equal(first["yf"], second["yf"])
    assert np.array_equal(first["train_libraries_source"], second["train_libraries_source"])
    assert not np.array_equal(first["xh"], second["xh"])


def test_training_normalization_excludes_heldout_library() -> None:
    genes = tuple(f"g{i}" for i in range(20))
    counts = np.arange(1, 101).reshape(5, 20)
    result = prepare_feature_split(csr_matrix(counts), csr_matrix(counts), genes)
    train, selected = result["train_indices"], result["selected_indices"]
    expected = np.log1p(10000 * counts[:, selected] / counts[:, train].sum(1)[:, None])
    assert np.allclose(result["xf"], expected, rtol=0, atol=float(4 * np.finfo(float).eps))


def test_zero_heldout_library_preserved_not_pseudocount_filled() -> None:
    genes = tuple(f"g{i}" for i in range(20))
    _, heldout = gene_partition(genes)
    counts = np.arange(1, 101).reshape(5, 20)
    counts[0, heldout] = 0
    result = prepare_feature_split(csr_matrix(counts), csr_matrix(counts), genes)
    assert not result["xh"][0].any()
    assert result["heldout_libraries_source"][0] == 0
