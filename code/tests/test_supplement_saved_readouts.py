"""Small independent checks for saved-result definitions and fail-closed identities."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from paper2_alignment import mosta_supplement_readouts as mosta
from paper2_alignment import xenium_supplement_readouts as xenium
from paper2_alignment.supplement_readouts import bound_files, member


@pytest.mark.parametrize(
    ("observed", "predicted", "expected"),
    [
        (5, 0, "tie"),
        (5, -2, "wrong_direction"),
        (0, 2, "query_at_median"),
        (5, 2, "helpful_move"),
        (5, 11, "harmful_overshoot"),
        (5, 10, "tie"),
    ],
)
def test_exact_median_accounting(observed: int, predicted: int, expected: str) -> None:
    kind, excess = xenium.category(Fraction(observed), Fraction(), Fraction(predicted))
    assert kind == expected
    assert excess == abs(observed - predicted) - abs(observed)


def test_spatial_controls_preserve_four_blocks_and_seed() -> None:
    xy = np.column_stack((np.arange(192) % 16, np.arange(192) // 16)).astype(float)
    ids = np.arange(192, dtype=np.int64)
    maps, blocks, _, _, _ = xenium._controls(xy, ids, 180101)
    other, *_ = xenium._controls(xy, ids, 180102)
    repeated, *_ = xenium._controls(xy, ids, 180101)
    assert maps.shape == (24 + 511, 192) and blocks.shape == (4, 48)
    np.testing.assert_array_equal(maps, repeated)
    np.testing.assert_array_equal(maps[:24], other[:24])
    assert not np.array_equal(maps[24:], other[24:])
    for mapping, order in zip(maps[:24], itertools.permutations(range(4)), strict=True):
        np.testing.assert_array_equal(mapping[blocks], blocks[list(order)])
    labels = np.empty(192, dtype=int)
    labels[blocks] = np.arange(4)[:, None]
    for mapping in maps[24:]:
        np.testing.assert_array_equal(np.sort(mapping), np.arange(192))
        np.testing.assert_array_equal(labels[mapping], labels)


def test_barycenters_retain_abstention_and_fixed_capacities() -> None:
    plan = np.zeros((192, 192))
    # Binary-exact weights keep this identity check independent of decimal roundoff.
    plan[np.arange(128), np.arange(128)] = 5 / 1024
    plan[np.arange(128, 160), np.arange(128, 160)] = 1 / 256
    xy = np.column_stack((np.arange(192), -np.arange(192))).astype(float)
    mass, prediction = xenium._predict(plan, xy)
    np.testing.assert_array_equal(prediction[:160], xy[:160])
    assert np.isnan(prediction[160:]).all() and np.count_nonzero(mass) == 160
    invalid = plan.copy()
    invalid[0, 0] += invalid[1, 1]
    invalid[1, 1] = 0
    with pytest.raises(ValueError, match="capacit"):
        xenium.validate_plan(invalid)
    with pytest.raises(ValueError, match="nonfinite"):
        xenium.validate_plan(np.full((192, 192), np.nan))


def test_fps_ties_and_inclusive_original_radius() -> None:
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
    assert xenium.farthest_points(xy, 3).tolist() == [0, 3, 1]
    queries = np.array([[30.0, 0.0], [np.nextafter(30.0, np.inf), 0.0]])
    count, maximum = xenium.coverage(queries, np.array([[0.0, 0.0]]))
    assert count == 1 and maximum > 30
    with pytest.raises(ValueError, match="quota"):
        xenium.farthest_points(xy, 5)


def test_projection_ties_use_literal_order_and_inclusive_thresholds() -> None:
    plan = np.array([[0.125, 0.125, 0], [0.125, 0, 0.125], [0, 0.125, 0.125]])
    donor = np.array(["A", "B", "B"])
    result = mosta.project_labels(
        plan, donor, {"recipient_capacity_threshold": 0.75, "label_vote_threshold": 0.5}
    )
    assert result["predicted_labels"].tolist() == ["A", "A", "B"]
    assert result["accepted"].tolist() == [True, True, True]
    assert result["top_label_tied"].tolist() == [True, True, False]


def test_region_mass_uses_transport_marginals_and_mass_squared(tmp_path: Path) -> None:
    plan = np.diag(np.repeat(0.25, 3))
    mosta.validate_plan(plan, 3, 0.75)
    fits = {}
    for axis in "xy":
        np.savez(
            tmp_path / (axis + "_predictions.npz"),
            **{arm + "_plans": np.stack([plan] * 3) for arm in mosta.BRANCHES},
        )
        np.savez(
            tmp_path / (axis + "_annotation_projection.npz"),
            source_reference=np.array(["A", "A", "B"]),
            target_reference=np.array(["A", "B", "B"]),
        )
        fits[axis] = {"branches": {arm: {"selected_start": 0} for arm in mosta.BRANCHES}}
    mosta.mass_tables(tmp_path, tmp_path, fits)
    with (tmp_path / "plan_summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 18
    assert float(rows[0]["same_region"]) == pytest.approx(2 / 3)
    assert float(rows[0]["independent_at_observed_margins"]) == pytest.approx(4 / 9)
    assert float(rows[0]["maximum_at_observed_margins"]) == pytest.approx(2 / 3)


def test_identity_checks_do_not_bypass_changed_inputs_or_require_review_files(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "science"
    folder.mkdir()
    data = folder / "numeric.bin"
    data.write_bytes(b"explicit-small-fixture")
    seal = {
        "numeric.bin": hashlib.sha256(data.read_bytes()).hexdigest(),
        "unused_private_history.json": "not-an-input",
    }
    (folder / "sha256_manifest.json").write_text(json.dumps(seal), encoding="utf-8")
    assert bound_files(tmp_path, "science", ["numeric.bin"]) == {
        "science/numeric.bin": seal["numeric.bin"]
    }
    data.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        bound_files(tmp_path, "science", ["numeric.bin"])
    with pytest.raises(ValueError, match="relative"):
        member(tmp_path, "../outside")
