"""Independent scalar scoring for both legacy native arms through pinned vendored PASTE2."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from test_p07_baselines import tiny_pair

from paper2_alignment.p07_baselines import execute_arm

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.paste2
@pytest.mark.parametrize("arm", ["B1", "B2"])
def test_native_arms_use_vendored_source_and_match_scalar_objective(
    tmp_path: Path, arm: str
) -> None:
    pair = tiny_pair()
    output = tmp_path / arm
    result = execute_arm(pair, arm, output, ROOT)
    plan = np.load(output / "plan.npy", allow_pickle=False)
    with (output / "upstream_source.json").open(encoding="utf-8") as handle:
        provenance = json.load(handle)
    assert provenance["files"]
    matrices = [np.load(output / (name + ".npy"), allow_pickle=False) for name in ["M", "C1", "C2"]]
    cost, left, right = matrices
    quadratic = sum(
        (left[i, k] - right[j, l]) ** 2 * plan[i, j] * plan[k, l]
        for i, k, j, l in itertools.product(range(5), range(5), range(4), range(4))
    )
    assert result["objective"] == pytest.approx(0.9 * float(np.sum(cost * plan)) + 0.1 * quadratic)
    assert np.min(plan) >= -1e-10
    assert np.sum(plan) == pytest.approx(pair.mass, abs=1e-10)
    assert np.all(plan.sum(axis=1) <= pair.source.capacities + 1e-10)
    assert np.all(plan.sum(axis=0) <= pair.target.capacities + 1e-10)
