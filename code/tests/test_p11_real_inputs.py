"""Check denominator preservation and identity-based nesting without reading real data."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from prepare_p11_real_inputs import _features, _nested_check


def test_features_preserve_training_universe_denominator() -> None:
    counts = csr_matrix(np.asarray([[2, 100, 3], [1, 100, 9]], dtype=float))
    source, target = _features([counts, counts], [0, 2], [2])
    expected = np.log1p(np.asarray([[6000], [9000]], dtype=float))
    np.testing.assert_array_equal(source, expected)
    np.testing.assert_array_equal(target, expected)


def test_nested_check_uses_identity_and_rejects_changed_rows(tmp_path: Path) -> None:
    archive = tmp_path / "previous.npz"
    previous = {
        "genes": np.asarray(["g1", "g2"]),
        "xf": np.asarray([[1.0, 2], [3, 4]]),
        "yf": np.asarray([[5.0, 6], [7, 8]]),
        "xz": np.asarray([[0.0, 1], [2, 3]]),
        "yz": np.asarray([[4.0, 5], [6, 7]]),
    }
    np.savez(archive, **previous)
    extended = {"genes": previous["genes"]}
    for key in ("xf", "yf", "xz", "yz"):
        extended[key] = np.vstack((previous[key][1], [-1, -1], previous[key][0]))
    rows = [np.asarray([11, 12, 10]), np.asarray([21, 22, 20])]
    _nested_check(extended, rows, [[10, 11], [20, 21]], archive)
    extended["xf"][2, 0] += 1e-10
    with pytest.raises(AssertionError):
        _nested_check(extended, rows, [[10, 11], [20, 21]], archive)
