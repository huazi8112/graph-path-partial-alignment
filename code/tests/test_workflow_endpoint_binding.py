"""Observation IDs and retained graph positions have intentionally different orders."""

from __future__ import annotations

import numpy as np
import pytest

from paper2_alignment.workflow_certificate_primitives import bind_endpoint_rows


def test_nonidentity_row_map_preserves_selected_observations() -> None:
    retained = np.asarray([10, 40, 20, 90], dtype=np.int64)
    raw = [90, 10]
    positions = bind_endpoint_rows(retained, raw)
    np.testing.assert_array_equal(positions, [3, 0])
    np.testing.assert_array_equal(retained[positions], raw)
    np.testing.assert_array_equal(bind_endpoint_rows(retained, raw, [3, 0]), positions)


def test_wrong_stored_position_or_discarded_observation_is_rejected() -> None:
    retained = np.asarray([10, 40, 20, 90], dtype=np.int64)
    with pytest.raises(ValueError, match="disagree"):
        bind_endpoint_rows(retained, [90, 10], [0, 3])
    with pytest.raises(ValueError, match="missing"):
        bind_endpoint_rows(retained, [30])
