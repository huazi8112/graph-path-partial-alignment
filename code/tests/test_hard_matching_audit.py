"""独立四指标、生产目标与枚举完整性检查；不使用研究队列。"""

from __future__ import annotations

from itertools import combinations, permutations, product
from math import comb, factorial
from typing import Any

import numpy as np
import pytest

from paper2_alignment.finite_identifiability import hard_plan
from paper2_alignment.hard_matching_audit import (
    enumerate_hard_objectives,
    hard_assignments,
    select_hard_minima,
)
from paper2_alignment.masked_relations import masked_feature_pair
from paper2_alignment.node_transport import NodeAttributeObjective
from paper2_alignment.objective import AlignmentObjective


def _fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(4701)
    obs: dict[str, Any] = {"feature_cost": rng.uniform(0.1, 1.0, (3, 3)), "mass": np.array(2 / 3)}
    for side in ("source", "target"):
        obs[side + "_coordinates"] = rng.normal(size=(3, 2))
        obs[side + "_features"] = rng.normal(size=(3, 4))
        obs[side + "_mass"] = np.full(3, 1 / 3)
        obs[side + "_mask"] = np.ones((3, 3), dtype=bool)
        distance = rng.uniform(0.2, 0.9, (3, 3))
        distance = (distance + distance.T) / 2
        relation = rng.uniform(0.2, 1.0, (3, 3))
        np.fill_diagonal(distance, 0)
        np.fill_diagonal(relation, 0)
        obs[side + "_geometry"] = distance
        obs[side + "_relation"] = relation
    settings = {
        "candidate_count": 8,
        "relative_edge_tolerance": 0.1,
        "max_edge_pairs": 512,
        "geometry_weight": 0.3,
        "communication_weight": 0.2,
        "node_weight": 0.2,
        "contrast": 0.35,
        "max_iterations": 100,
        "tolerance": 1e-7,
        "feasibility_tolerance": 1e-7,
        "time_budget_seconds": 1,
        "node_rounds": 10,
        "node_inner_iterations": 10,
        "audit_tolerance": 1e-8,
    }
    return obs, settings


@pytest.mark.parametrize("n,k", [(3, 1), (3, 2), (4, 3), (6, 4)])
def test_complete_enumeration_and_lex_order(n: int, k: int) -> None:
    source, target = hard_assignments(n, k)
    edges = [tuple(zip(s.tolist(), t.tolist())) for s, t in zip(source, target)]
    independent = {
        tuple(zip(s, t)) for s in combinations(range(n), k) for t in permutations(range(n), k)
    }
    assert len(edges) == len(set(edges)) == comb(n, k) ** 2 * factorial(k)
    assert set(edges) == independent and edges == sorted(edges)


def test_nonzero_feature_and_directed_structure_match_independent_reference() -> None:
    obs, settings = _fixture()
    scores = enumerate_hard_objectives(obs, settings)
    geometry = ("geometry", obs["source_geometry"], obs["target_geometry"], 0.3)
    relation = ("relation", obs["source_relation"], obs["target_relation"], 0.2)
    full = AlignmentObjective(obs["feature_cost"], [geometry, relation], 2 / 3)
    base = AlignmentObjective(obs["feature_cost"], [geometry], 2 / 3)
    fx, fy = masked_feature_pair(
        obs["source_relation"],
        obs["target_relation"],
        obs["source_mask"],
        obs["target_mask"],
        0.35,
        "distribution",
    )
    node = NodeAttributeObjective(base, fx, fy, 0.2)
    for index, (s, t) in enumerate(zip(scores["sources"], scores["targets"])):
        plan = hard_plan(3, tuple(s), tuple(t))
        assert abs(full.evaluate(plan)[0] - scores["full_fixed"][index]) < 1e-12
        assert abs(node.evaluate(plan)[0] - scores["node_distribution"][index]) < 1e-12
        feature = sum(obs["feature_cost"][i, j] / 2 for i, j in zip(s, t))
        structure = 0.0
        for key, weight in (("geometry", 0.3), ("relation", 0.2)):
            direct = (
                sum(
                    (obs["source_" + key][i, ell] - obs["target_" + key][j, h]) ** 2
                    * plan[i, j]
                    * plan[ell, h]
                    for i, j, ell, h in product(range(3), repeat=4)
                )
                / (2 / 3) ** 2
            )
            assert abs(weight * direct - scores[key][index]) < 1e-12
            structure += weight * direct
        assert abs(feature + structure - scores["full_fixed"][index]) < 1e-12


@pytest.mark.parametrize("change", ["labels", "mass", "capacity"])
def test_invalid_or_privileged_inputs_rejected(change: str) -> None:
    obs, settings = _fixture()
    if change == "labels":
        obs["source_ids"] = np.arange(3)
    elif change == "mass":
        obs["mass"] = np.array(0.5)
    else:
        obs["source_mass"][0] += 0.01
    with pytest.raises(ValueError):
        enumerate_hard_objectives(obs, settings)


def test_near_minima_do_not_replace_actual_numeric_minimum() -> None:
    obs, settings = _fixture()
    scores = enumerate_hard_objectives(obs, settings)
    scores["full_fixed"] = np.ones(len(scores["full_fixed"]))
    scores["full_fixed"][1] -= 1e-10
    chosen = select_hard_minima(scores, 1e-8)["full_fixed"]
    assert chosen["selected_index"] == 1 and chosen["near_count"] == 18
