"""Independent geometric examples for restored deterministic readout producers."""

from pathlib import Path

import numpy as np
import pytest

from paper2_alignment.xenium_roi_inputs import decode_lz4, read_rois
from score_dlpfc_displacement import predictions, summarize


def test_literal_roi_block_decodes_exactly_and_rejects_wrong_output_size() -> None:
    assert decode_lz4(b"\x30abc", 3) == b"abc"
    with pytest.raises(ValueError):
        decode_lz4(b"\x30abc", 4)
    with pytest.raises(ValueError):
        decode_lz4(b"\x00\x00\x00", 4)


def test_fixed_mass_identity_plan_retains_abstentions_as_undefined() -> None:
    plan = np.zeros((384, 384))
    plan[np.arange(288), np.arange(288)] = 1 / 384
    xy = np.column_stack((np.arange(384), np.zeros(384))).astype(float)
    marginal, values = predictions(plan, xy)
    np.testing.assert_allclose(values[:288], xy[:288], rtol=float(2 * np.finfo(float).eps), atol=0)
    assert np.isnan(values[288:]).all()
    assert np.count_nonzero(marginal > 1e-12) == 288


def test_displacement_summary_never_counts_abstentions_as_zero_error() -> None:
    row = summarize(
        np.array([True, True, True]),
        np.array([0.1, 0.0, 0.1]),
        np.array([0.1, 0.1, 0.0]),
        np.array([4.0, np.nan, np.nan]),
    )
    assert row["eligible"] == 3 and row["common"] == 1
    assert row["pp_only"] == row["ss_only"] == 1
    assert row["mean_pitch"] == 4


def test_empty_joint_subset_reports_undefined_displacement() -> None:
    row = summarize(np.array([True]), np.array([0.0]), np.array([0.0]), np.array([np.nan]))
    assert row["common"] == 0
    assert row["mean_pitch"] is None and row["maximum_pitch"] is None


def test_roi_identity_is_checked_before_any_archive_decode(tmp_path: Path) -> None:
    archive = tmp_path / "sandbox.zarr.zip"
    archive.write_bytes(b"changed provider payload")
    with pytest.raises(ValueError, match="public ROI archive changed"):
        read_rois(archive, "0" * 64)


def test_coupling_with_wrong_fixed_mass_is_rejected() -> None:
    plan = np.eye(384) / 384
    xy = np.column_stack((np.arange(384), np.zeros(384))).astype(float)
    with pytest.raises(ValueError, match="Fixed mass mismatch"):
        predictions(plan, xy)
