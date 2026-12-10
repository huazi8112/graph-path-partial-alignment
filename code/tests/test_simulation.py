import numpy as np

from paper2_alignment.objective import structure_value_gradient
from paper2_alignment.relations import directed_kernel
from paper2_alignment.simulation import make_partial_pair, make_symmetry_case


def test_crop_inherits_identity_mass_and_is_reproducible() -> None:
    a, b = make_partial_pair(100, 8), make_partial_pair(100, 8)
    assert np.array_equal(a["feature_cost"], b["feature_cost"])
    assert np.all(a["source_mass"] == 0.01)
    assert a["mass"] == len(np.intersect1d(a["source_ids"], a["target_ids"])) / 100


def test_symmetry_case_has_geometric_ties_but_relation_breaks_ties() -> None:
    da, db, ka, kb, candidates = make_symmetry_case(11)
    geometry, relation = {}, {}
    for name, matches in candidates.items():
        plan = np.zeros_like(da)
        plan[np.arange(len(da)), matches] = 1 / len(da)
        geometry[name] = structure_value_gradient(plan, da, db)[0]
        relation[name] = structure_value_gradient(plan, ka, kb)[0]
    assert max(abs(v) for v in geometry.values()) < 1e-12
    assert abs(relation["identity"]) < 1e-12
    assert min(v for k, v in relation.items() if k != "identity") > 1e-5


def test_kernel_is_directed_and_has_no_self_edges() -> None:
    k = directed_kernel([[0, 0], [0.1, 0], [0, 0.1]], [1, 2, 3], [3, 1, 2])
    assert np.all(np.diag(k) == 0)
    assert not np.allclose(k, k.T)
