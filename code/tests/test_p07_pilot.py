"""Pilot selection and inherited-input tests; no real mother or alignment solve."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from paper2_alignment.p07_contracts import backend_mass, load_prediction
from paper2_alignment.p07_prediction import feasible_initial, require_feasible
from prepare_p07_pilot import choose_identities, load_private, subset_case
from run_p07_baselines import make_fixture


def test_hash_sample_matches_independent_sort_and_set_order() -> None:
    population = {f"b{i}" for i in range(100)}
    expected = sorted(
        population, key=lambda x: hashlib.sha256(("fixed|sample|" + x).encode()).hexdigest()
    )[:40]
    assert choose_identities(population, 40, "sample", "fixed") == tuple(expected)
    assert choose_identities(set(reversed(sorted(population))), 40, "sample", "fixed") == tuple(
        expected
    )


@pytest.mark.parametrize("count", [0, 101])
def test_invalid_count_does_not_fall_back(count: int) -> None:
    with pytest.raises(ValueError):
        choose_identities({f"b{i}" for i in range(100)}, count, "sample", "fixed")


def test_subsets_keep_features_scale_and_private_order(tmp_path: Path) -> None:
    bundle = make_fixture(tmp_path)
    parent = load_prediction(bundle / "public/partial.npz")
    private = load_private(bundle / "private/partial.json")
    population = set(private.source_barcodes) | set(private.target_barcodes)
    chosen = set(choose_identities(population, 40, "fixture", "fixed"))
    result, mapping = subset_case(parent, private, chosen, complete=False)
    sx = [i for i, key in enumerate(private.source_barcodes) if key in chosen]
    sy = [i for i, key in enumerate(private.target_barcodes) if key in chosen]
    np.testing.assert_array_equal(result.source.features, parent.source.features[sx])
    np.testing.assert_array_equal(result.target.coordinates, parent.target.coordinates[sy])
    assert (
        result.gene_ids == parent.gene_ids
        and result.common_spacing_pixels == parent.common_spacing_pixels
    )
    weight = 1 / max(len(sx), len(sy))
    assert result.mass == len(mapping.true_pairs()) * weight
    np.testing.assert_array_equal(result.source.node_index, np.arange(len(sx)))
    assert mapping.source_parent_rows == tuple(private.source_parent_rows[i] for i in sx)


def test_too_small_subset_is_failure_not_resampling(tmp_path: Path) -> None:
    bundle = make_fixture(tmp_path)
    with pytest.raises(ValueError, match="too few"):
        subset_case(
            load_prediction(bundle / "public/partial.npz"),
            load_private(bundle / "private/partial.json"),
            {"fixture_1"},
            complete=False,
        )


def test_408_capacity_roundoff_keeps_nominal_mass_and_strict_initial() -> None:
    capacities = np.full(408, 1.0 / 408)
    before = capacities.copy()
    assert capacities.sum() < 1.0
    effective = backend_mass(capacities, capacities, 1.0)
    assert effective == capacities.sum() and 1.0 - effective == 2.220446049250313e-16
    plan = feasible_initial(capacities, capacities, 1.0)
    require_feasible(plan, capacities, capacities, 1.0)
    assert np.all(plan.sum(0) <= capacities) and np.all(plan.sum(1) <= capacities)
    np.testing.assert_array_equal(before, capacities)


def test_mass_roundoff_does_not_accept_real_excess() -> None:
    with pytest.raises(ValueError, match="beyond"):
        backend_mass(np.ones(2), np.ones(2), 2.000001)
    assert backend_mass(np.ones(2), np.ones(2), 0.4) == 0.4
