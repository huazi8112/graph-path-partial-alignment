"""Small new-adapter invariants; no downloaded-data reads and no optimizers."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.dlpfc_inputs import (
    DlpfcMetadata,
    align_columns,
    common_genes,
    select_rows,
    split_features,
)


def rules() -> dict:
    return {
        "selection": {
            "nodes_per_section": 3,
            "selection_prefix": "fixture-select",
            "anonymous_order_prefix": "fixture-order",
        },
        "genes": {"split_prefix": "fixture-split", "maximum_input_genes": 4},
    }


def metadata(eligible: np.ndarray) -> DlpfcMetadata:
    return DlpfcMetadata(
        "sample",
        Path("never-opened.h5"),
        tuple("abcd"),
        tuple("xyz"),
        np.zeros((4, 2)),
        eligible,
    )


def test_sampling_qc_and_deterministic_order() -> None:
    selected = select_rows(metadata(np.array([True, False, True, True])), rules())
    assert set(selected) == {0, 2, 3}
    assert np.array_equal(selected, select_rows(metadata(np.array([1, 0, 1, 1])), rules()))


def test_no_automatic_sample_size_change() -> None:
    with pytest.raises(ValueError, match="Insufficient"):
        select_rows(metadata(np.array([1, 0, 1, 0])), rules())


def test_join_and_permuted_columns() -> None:
    genes = common_genes(("b", "d", "a", "c"), ("e", "c", "b", "a"))
    assert genes == ("a", "b", "c")
    counts = csr_matrix([[20, 40, 10, 30]])
    result = align_columns(counts, ("b", "d", "a", "c"), genes)
    assert np.array_equal(result.toarray(), [[10, 20, 30]])
    assert np.array_equal(counts.toarray(), [[20, 40, 10, 30]])


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        common_genes(("a", "a", "b"), ("a", "b", "c"))


def test_heldout_values_never_change_public_features() -> None:
    genes = tuple(f"g{i}" for i in range(20))
    counts = csr_matrix(np.arange(1, 101).reshape(5, 20))
    first = split_features(counts, counts[::-1], genes, rules())
    changed = counts.toarray()
    changed[:, first["heldout"][0]] *= 1000
    second = split_features(csr_matrix(changed), csr_matrix(changed[::-1]), genes, rules())
    assert first["input_genes"] == second["input_genes"]
    assert np.array_equal(first["xf"], second["xf"])
    assert np.array_equal(first["yf"], second["yf"])
    assert not np.array_equal(first["xh"], second["xh"])


def test_target_does_not_select_features() -> None:
    genes = tuple(f"g{i}" for i in range(20))
    source = csr_matrix(np.arange(1, 101).reshape(5, 20))
    first = split_features(source, source, genes, rules())
    changed = source.toarray()
    changed[:, first["training"][0]] = [10000, 1, 10000, 1, 10000]
    second = split_features(source, csr_matrix(changed), genes, rules())
    assert first["input_genes"] == second["input_genes"]


def test_zero_training_library_stops() -> None:
    with pytest.raises(ValueError, match="Zero-UMI"):
        split_features(
            csr_matrix((3, 20)), csr_matrix((3, 20)), tuple(map(str, range(20))), rules()
        )


def test_zero_heldout_is_retained() -> None:
    genes = tuple(f"g{i}" for i in range(20))
    dense = np.arange(1, 101).reshape(5, 20)
    first = split_features(csr_matrix(dense), csr_matrix(dense), genes, rules())
    dense[:, first["heldout"]] = 0
    second = split_features(csr_matrix(dense), csr_matrix(dense), genes, rules())
    assert np.array_equal(first["xf"], second["xf"])
    assert second["xh"].shape[0] == 5 and np.count_nonzero(second["xh"]) == 0
